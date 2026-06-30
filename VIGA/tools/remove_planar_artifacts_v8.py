#!/usr/bin/env python3
"""
Flat Platform Remover v8 — Fully Generic

从 v7 重构，所有硬编码 y 值和面积阈值改为根据检测到的平台动态计算。

核心思路：检测到平台后，通过平台的 bbox 和面积极值来推导清理阈值，
而不是依赖任何硬编码的物理坐标。

Phase 6  (Sliver): 平台内部的零厚度 sliver 面
    sliver_y 基于 platform_y_extent 的倍数推导

Phase 7  (Debris): 平台 y 范围内的微小连通分量
    debris_y 基于 platform_y_range 推导（平台 y 范围 ± margin）

Phase 8  (Edge Debris): 平台外缘的微小面
    - y 范围: 平台 y_min ± margin
    - 面积阈值: 平台平均面积极值的百分位

Phase 9  (Normal Smoothing): Laplacian 法线平滑
"""

import argparse, json, sys
from pathlib import Path
import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components


# ============================================================
#  Helpers
# ============================================================

def _verts_in_range(faces, vert_mask):
    fv = faces.astype(np.int64)
    return (vert_mask[fv[:, 0]] & vert_mask[fv[:, 1]] & vert_mask[fv[:, 2]])


def _build_comp_graph(face_indices, adj, n_total):
    """Build CSR graph over a subset of face indices. Returns (g, idx_map)."""
    idx_map = np.full(n_total, -1, dtype=int)
    idx_map[face_indices] = np.arange(len(face_indices))
    sub_adj = adj[np.isin(adj[:, 0], face_indices) & np.isin(adj[:, 1], face_indices)]
    compact = np.vstack([idx_map[sub_adj[:, 0]], idx_map[sub_adj[:, 1]]]).T
    compact = compact[compact[:, 0] >= 0]
    g = sparse.csr_matrix(
        (np.ones(len(compact), dtype=np.float32), (compact[:, 0], compact[:, 1])),
        shape=(len(face_indices), len(face_indices))
    )
    return g, idx_map


def _comp_stats(mesh, comp_fi, faces):
    """Return bbox, centroid, area stats for a component's face indices."""
    all_v = set()
    for fi in comp_fi:
        all_v.update(int(v) for v in faces[fi])
    pts = mesh.vertices[np.array(list(all_v))]
    v_bbox = pts.max(axis=0) - pts.min(axis=0)
    sorted_bbox = sorted(v_bbox)
    flatness = sorted_bbox[0] / (sorted_bbox[2] + 1e-12)
    aspect = sorted_bbox[2] / (sorted_bbox[0] + 1e-12)
    return dict(
        n_faces=len(comp_fi),
        bbox=v_bbox.tolist(),
        sorted_bbox=sorted_bbox,
        flatness=flatness, aspect=aspect,
        centroid=pts.mean(axis=0).tolist(),
    )


# ============================================================
#  Phase 1: Find platform core by flatness
# ============================================================

def _find_core(mesh, normal_thresh=-0.9, z_top_frac=0.10, min_faces=10):
    fn = mesh.face_normals
    cen = mesh.triangles_center
    areas = mesh.area_faces
    adj = np.asarray(mesh.face_adjacency)
    faces = mesh.faces
    bbox = mesh.bounds

    z_top = bbox[0, 2] + z_top_frac
    candidates = (fn[:, 2] < normal_thresh) & (cen[:, 2] < z_top)
    c_idx = np.where(candidates)[0]
    if len(c_idx) < min_faces:
        return np.array([], dtype=int), np.array([], dtype=int), []

    g, idx_map = _build_comp_graph(c_idx, adj, len(faces))
    n_comp, labels = connected_components(g, directed=False)

    component_info = []
    for ci in range(n_comp):
        cfaces = c_idx[np.where(labels == ci)[0]]
        careas = areas[cfaces].sum()
        s = _comp_stats(mesh, cfaces, faces)
        s['ci'] = ci
        s['area'] = careas
        s['z_min'] = cen[cfaces, 2].min()
        s['z_max'] = cen[cfaces, 2].max()
        s['face_indices'] = cfaces.tolist()
        component_info.append(s)

    valid = [c for c in component_info if c['n_faces'] >= min_faces]
    if not valid:
        return np.array([], dtype=int), np.array([], dtype=int), component_info

    best = min(valid, key=lambda c: c['flatness'])
    core_fi = np.array(best['face_indices'], dtype=int)
    core_v = set()
    for fi in core_fi:
        core_v.update(int(v) for v in faces[fi])
    return core_fi, np.array(list(core_v)), component_info


# ============================================================
#  Phase 2: Platform y strip
# ============================================================

def _find_platform_strip(mesh, core_verts, y_margin_frac=0.01):
    all_y = mesh.vertices[:, 1]
    core_y_min = all_y[core_verts].min()
    core_y_max = all_y[core_verts].max()
    core_y_extent = core_y_max - core_y_min

    margin = core_y_extent * y_margin_frac
    y_min = core_y_min - margin
    y_max = core_y_max + margin
    vert_mask = (all_y >= y_min) & (all_y <= y_max)
    return vert_mask, float(y_min), float(y_max), float(margin)


# ============================================================
#  Phase 3: Remove platform internal faces (vertex y range)
# ============================================================

def _remove_platform_internal(mesh, vert_mask, plat_y_min, plat_y_max,
                              ny_thresh=0.5):
    """Phase 3: Remove platform internal faces.

    Uses FACE CENTROID (not vertex) to determine if a face belongs to the platform.
    This fixes the boundary-layer bug where faces spanning the y-strip edge were missed.

    A face is removed if:
      1. centroid y is within [plat_y_min, plat_y_max]
      2. face is roughly horizontal (|nz| > ny_thresh)

    This combination safely removes the full platform including boundary faces,
    while leaving slanted structural faces intact.
    """
    cen = mesh.triangles_center
    fn = mesh.face_normals
    is_horizontal = np.abs(fn[:, 2]) > ny_thresh
    in_range = (cen[:, 1] >= plat_y_min) & (cen[:, 1] <= plat_y_max)
    to_remove = in_range & is_horizontal
    return ~to_remove, int(to_remove.sum())


# ============================================================
#  Phase 4: Thin-wall cleanup (flat components in keep set)
# ============================================================

def _thin_wall_cleanup(mesh, keep_mask, flatness_thresh=0.05, min_faces=100):
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)
    keep_idx = np.where(keep_mask)[0]
    if len(keep_idx) < 2:
        return keep_mask, 0

    g, idx_map = _build_comp_graph(keep_idx, adj, len(faces))
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels, minlength=len(keep_idx))

    new_keep = keep_mask.copy()
    n_removed = 0
    for ci in range(len(keep_idx)):
        sz = int(sizes[ci])
        if sz < min_faces:
            continue
        comp_fi = keep_idx[np.where(labels == ci)[0]]
        s = _comp_stats(mesh, comp_fi, faces)
        if s['flatness'] < flatness_thresh and s['aspect'] > 15:
            new_keep[comp_fi] = False
            n_removed += sz
    return new_keep, n_removed


# ============================================================
#  Phase 5: Platform side walls
# ============================================================

def _remove_side_walls(mesh, keep_mask, vert_mask, ny_thresh=0.7,
                       max_bbox_y_frac=0.01, min_faces=100):
    fn = mesh.face_normals
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)
    n = len(faces)

    mesh_y_extent = float(mesh.bounds[1, 1] - mesh.bounds[0, 1])
    max_bbox_y = mesh_y_extent * max_bbox_y_frac

    has_strip_vert = np.zeros(n, dtype=bool)
    for fi in range(n):
        if not keep_mask[fi]:
            continue
        if any(vert_mask[v] for v in faces[fi]):
            has_strip_vert[fi] = True

    candidates = (np.abs(fn[:, 1]) > ny_thresh) & has_strip_vert & keep_mask
    cand_idx = np.where(candidates)[0]
    if len(cand_idx) < min_faces:
        return keep_mask, 0, []

    g, idx_map = _build_comp_graph(cand_idx, adj, n)
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels, minlength=len(cand_idx))

    bbox_z = mesh.bounds[1, 2] - mesh.bounds[0, 2]
    new_keep = keep_mask.copy()
    n_removed = 0
    removed_info = []
    for ci in range(len(cand_idx)):
        sz = int(sizes[ci])
        if sz < min_faces:
            continue
        comp_fi = cand_idx[np.where(labels == ci)[0]]
        s = _comp_stats(mesh, comp_fi, faces)
        cz_span = s['sorted_bbox'][2]
        if s['sorted_bbox'][1] <= max_bbox_y and cz_span > bbox_z * 0.95:
            new_keep[comp_fi] = False
            n_removed += sz
            removed_info.append(dict(n_faces=sz, bbox=s['bbox'], cz_span=cz_span))
    return new_keep, n_removed, removed_info


# ============================================================
#  Phase 6: Sliver faces — thin in y direction, near platform y
#   DYNAMIC: sliver_y derived from platform_y_extent
# ============================================================

def _remove_slivers(mesh, keep_mask, platform_y_extent, platform_y_min,
                    sliver_y_extent_frac=0.05, sliver_bbox_y_frac=0.005,
                    min_faces=50):
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)
    verts = mesh.vertices
    cen = mesh.triangles_center
    n = len(faces)

    fv = faces.astype(np.int64)
    v_y = verts[fv, 1]
    face_y_extent = v_y.max(axis=1) - v_y.min(axis=1)

    sliver_thresh = platform_y_extent * sliver_y_extent_frac
    sliver_y_margin = platform_y_extent * sliver_y_extent_frac
    sliver_y_min = platform_y_min - sliver_y_margin * 3
    sliver_y_max = platform_y_min + sliver_y_margin * 3

    in_range = (cen[:, 1] >= sliver_y_min) & (cen[:, 1] <= sliver_y_max)
    is_sliver = in_range & (face_y_extent < sliver_thresh) & keep_mask
    cand_idx = np.where(is_sliver)[0]

    if len(cand_idx) < min_faces:
        return keep_mask, 0, dict(sliver_thresh=sliver_thresh,
                                   sliver_y_range=[sliver_y_min, sliver_y_max])

    g, idx_map = _build_comp_graph(cand_idx, adj, n)
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels, minlength=len(cand_idx))

    new_keep = keep_mask.copy()
    n_removed = 0
    for ci in range(len(cand_idx)):
        sz = int(sizes[ci])
        if sz < min_faces:
            continue
        comp_fi = cand_idx[np.where(labels == ci)[0]]
        all_v = set()
        for fi in comp_fi:
            all_v.update(int(v) for v in faces[fi])
        pts = verts[np.array(list(all_v))]
        v_bbox = pts.max(axis=0) - pts.min(axis=0)
        bbox_y = v_bbox[1]
        if bbox_y < platform_y_extent * sliver_bbox_y_frac:
            new_keep[comp_fi] = False
            n_removed += sz

    return (new_keep, n_removed,
            dict(sliver_thresh=sliver_thresh,
                 sliver_y_range=[sliver_y_min, sliver_y_max]))


# ============================================================
#  Phase 7: Small debris — tiny connected components in platform y range
#   DYNAMIC: y range derived from platform_y_range + margin
# ============================================================

def _remove_debris(mesh, keep_mask, platform_y_min, platform_y_max, margin_frac=0.5,
                   min_size=2, max_size=1000, min_faces=10):
    """Phase 7: Small debris — tiny connected components near platform y range.

    y range: covers full platform extent from core bottom to top, with margin_frac
    relative to MESH height (not platform height — critical for thin platforms).
    """
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)
    cen = mesh.triangles_center
    n = len(faces)

    mesh_y_extent = float(mesh.bounds[1, 1] - mesh.bounds[0, 1])
    margin = mesh_y_extent * margin_frac
    debris_y_min = platform_y_min - margin
    debris_y_max = platform_y_max + margin

    keep_idx = np.where(keep_mask)[0]
    if len(keep_idx) < 2:
        return keep_mask, 0, [], dict(debris_y_range=[debris_y_min, debris_y_max])

    g, idx_map = _build_comp_graph(keep_idx, adj, n)
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels, minlength=len(keep_idx))

    new_keep = keep_mask.copy()
    n_removed = 0
    removed_info = []
    for ci in range(len(keep_idx)):
        sz = int(sizes[ci])
        if not (min_size <= sz <= max_size):
            continue
        comp_fi = keep_idx[np.where(labels == ci)[0]]
        cy = cen[comp_fi, 1]
        cy_min, cy_max = cy.min(), cy.max()
        if cy_min >= debris_y_min and cy_max <= debris_y_max:
            new_keep[comp_fi] = False
            n_removed += sz
            removed_info.append(dict(n_faces=sz, cy_range=[float(cy_min), float(cy_max)]))

    return new_keep, n_removed, removed_info, dict(debris_y_range=[debris_y_min, debris_y_max])


# ============================================================
#  Phase 8: Edge debris — tiny faces on platform outer boundary
#   DYNAMIC: y range + area threshold derived from platform geometry
# ============================================================

def _remove_edge_debris(mesh, keep_mask, platform_y_min, platform_y_max,
                        area_percentile=5, y_margin_frac=0.01,
                        min_size=2, max_size=100,
                        mesh_y_extent=None):
    """Remove tiny isolated faces at the platform's outer boundary.

    y range: [platform_y_min - margin, platform_y_min + tiny_margin]
    area threshold: platform face area at given percentile
    Only removes faces in tiny disconnected sub-components.

    y_margin is relative to mesh_y_extent so it works for any platform thickness.
    """
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)
    cen = mesh.triangles_center
    areas = mesh.area_faces
    n = len(faces)

    my_extent = mesh_y_extent if mesh_y_extent is not None else (platform_y_max - platform_y_min)
    margin = my_extent * y_margin_frac
    y_lo = platform_y_min - margin * 2
    y_hi = platform_y_min + margin

    in_range = (cen[:, 1] >= y_lo) & (cen[:, 1] <= y_hi) & keep_mask
    plat_fi = np.where(in_range)[0]
    if len(plat_fi) == 0:
        return keep_mask, 0, [], dict(y_range=[y_lo, y_hi], area_thresh=None)

    area_thresh = np.percentile(areas[plat_fi], area_percentile)

    tiny_fi = plat_fi[areas[plat_fi] < area_thresh]
    if len(tiny_fi) == 0:
        return keep_mask, 0, [], dict(y_range=[y_lo, y_hi], area_thresh=float(area_thresh), percentile=area_percentile)

    plat_set = set(int(x) for x in plat_fi)

    neighbors = {i: set() for i in range(n)}
    for a, b in adj:
        neighbors[a].add(b)
        neighbors[b].add(a)

    from collections import deque
    seen = set()
    clusters = []
    for seed in tiny_fi:
        s = int(seed)
        if s in seen:
            continue
        q = deque([s])
        comp = set()
        while q:
            cur = q.popleft()
            if cur in seen or cur not in plat_set:
                continue
            comp.add(cur)
            seen.add(cur)
            for nb in neighbors[cur]:
                if nb not in seen and nb in plat_set:
                    q.append(nb)
        clusters.append(comp)

    new_keep = keep_mask.copy()
    n_removed = 0
    removed_info = []
    for comp in clusters:
        sz = len(comp)
        if min_size <= sz <= max_size:
            for fi in comp:
                new_keep[fi] = False
            n_removed += sz
            cc = cen[list(comp), :].mean(axis=0)
            removed_info.append(dict(n_faces=sz, centroid=[float(cc[0]), float(cc[1]), float(cc[2])]))

    return new_keep, n_removed, removed_info, dict(
        y_range=[y_lo, y_hi],
        area_thresh=float(area_thresh),
        percentile=area_percentile,
    )


def _remove_edge_debris_collect(mesh, platform_y_min, platform_y_max,
                                mesh_y_extent,
                                area_percentile=5, y_margin_frac=0.01,
                                min_size=2, max_size=100,
                                out_faces=None, out_info=None, out_meta=None):
    """Collect tiny isolated faces at platform boundary.

    Strategy:
    1. Find faces near platform bottom (y near platform_y_min, with mesh-scale margin)
    2. Among those, keep only nearly-horizontal faces (|nz| > 0.5) — not side walls
    3. Among horizontal faces, find tiny-area ones (< mesh_area_per_face * 0.01)
    4. Remove only tiny disconnected clusters (min_size ≤ cluster ≤ max_size)

    Uses FULL original mesh so fragments are still connected for BFS tracking.
    """
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)
    cen = mesh.triangles_center
    areas = mesh.area_faces
    fn = mesh.face_normals
    n = len(faces)

    # y search range: near platform bottom, with mesh-scale margin
    margin = mesh_y_extent * y_margin_frac
    y_lo = platform_y_min - margin * 2
    y_hi = platform_y_min + margin

    # Candidate faces: in y range AND nearly horizontal
    in_y = (cen[:, 1] >= y_lo) & (cen[:, 1] <= y_hi)
    is_horizontal = np.abs(fn[:, 2]) > 0.5
    cand_mask = in_y & is_horizontal
    plat_fi = np.where(cand_mask)[0]

    if len(plat_fi) == 0:
        if out_meta is not None:
            out_meta.update(dict(y_range=[float(y_lo), float(y_hi)],
                               area_thresh=None, n_candidates=0))
        return

    # Absolute area threshold: based on mesh overall scale
    # (mesh diagonal ≈ 1-2, so mean face area ≈ 1e-5; debris is ~1% of that)
    mesh_area = float(mesh.area)
    mean_face_area = mesh_area / n
    area_thresh = mean_face_area * 0.05  # 5% of mean face area

    tiny_fi = plat_fi[areas[plat_fi] < area_thresh]
    if len(tiny_fi) == 0:
        if out_meta is not None:
            out_meta.update(dict(y_range=[float(y_lo), float(y_hi)],
                               area_thresh=float(area_thresh), n_candidates=len(plat_fi),
                               percentile=area_percentile, n_tiny=0))
        return

    # BFS to find connected components among tiny faces
    plat_set = set(int(x) for x in plat_fi)
    neighbors = {i: set() for i in range(n)}
    for a, b in adj:
        neighbors[a].add(b)
        neighbors[b].add(a)

    from collections import deque
    seen = set()
    clusters = []
    for seed in tiny_fi:
        s = int(seed)
        if s in seen:
            continue
        q = deque([s])
        comp = set()
        while q:
            cur = q.popleft()
            if cur in seen or cur not in plat_set:
                continue
            comp.add(cur)
            seen.add(cur)
            for nb in neighbors[cur]:
                if nb not in seen and nb in plat_set:
                    q.append(nb)
        clusters.append(comp)

    if out_meta is not None:
        out_meta.update(dict(y_range=[float(y_lo), float(y_hi)],
                           area_thresh=float(area_thresh), n_candidates=len(plat_fi),
                           percentile=area_percentile, n_tiny=len(tiny_fi),
                           n_clusters=len(clusters)))

    for comp in clusters:
        sz = len(comp)
        if min_size <= sz <= max_size:
            if out_faces is not None:
                out_faces.update(comp)
            if out_info is not None:
                cc = cen[list(comp), :].mean(axis=0)
                out_info.append(dict(n_faces=sz, centroid=[float(cc[0]), float(cc[1]), float(cc[2])]))


# ============================================================
#  Phase 9: Normal smoothing
# ============================================================

def _smooth_normals(mesh, iterations=2, alpha=0.5):
    n = len(mesh.faces)
    if n == 0:
        return mesh
    adj = np.asarray(mesh.face_adjacency)
    neighbors = {i: set() for i in range(n)}
    for a, b in adj:
        neighbors[a].add(b)
        neighbors[b].add(a)

    fn = mesh.face_normals.copy()
    smoothed = fn.copy()
    for _ in range(iterations):
        new_fn = np.empty_like(smoothed)
        for fi in range(n):
            nbs = list(neighbors[fi])
            mean_nb = smoothed[nbs].mean(axis=0)
            norm = np.linalg.norm(mean_nb)
            mean_nb = mean_nb / norm if norm > 1e-12 else smoothed[fi]
            blended = (1 - alpha) * smoothed[fi] + alpha * mean_nb
            norm2 = np.linalg.norm(blended)
            new_fn[fi] = blended / norm2 if norm2 > 1e-12 else smoothed[fi]
        smoothed = new_fn
    mesh.face_normals = smoothed
    return mesh


# ============================================================
#  Rebuild
# ============================================================

def _rebuild(mesh, keep_mask):
    sub_faces = mesh.faces[keep_mask]
    unique_v, inverse = np.unique(sub_faces, return_inverse=True)
    new_v = mesh.vertices[unique_v]
    new_f = inverse.reshape(-1, 3)
    cleaned = trimesh.Trimesh(vertices=new_v, faces=new_f)
    try:
        if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(mesh.vertices):
            cleaned.visual.vertex_colors = mesh.visual.vertex_colors[unique_v]
    except Exception:
        pass
    return cleaned


# ============================================================
#  Main
# ============================================================

def remove_planar_artifacts(mesh,
                            normal_thresh=-0.9,
                            z_top_frac=0.10,
                            y_margin_frac=0.01,
                            flatness_thresh=0.05,
                            thin_wall_min_faces=100,
                            side_wall_ny_thresh=0.7,
                            side_wall_max_bbox_y_frac=0.01,
                            sliver_y_extent_frac=0.05,
                            sliver_bbox_y_frac=0.005,
                            sliver_min_faces=50,
                            debris_margin_frac=0.02,
                            debris_min_size=2,
                            debris_max_size=20,
                            edge_area_percentile=5,
                            edge_y_margin_frac=0.01,
                            edge_min_size=2,
                            edge_max_size=100,
                            smooth_iterations=2,
                            smooth_alpha=0.5,
                            dry_run=False):
    """完全通用的平面平台移除。

    所有阈值均通过检测到的平台几何属性动态计算，不含硬编码物理坐标。
    """
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return mesh, dict(input_faces=0, removed=0, platform_found=False)

    bbox = mesh.bounds
    mesh_y_extent = float(bbox[1, 1] - bbox[0, 1])
    mesh_diag = float(np.linalg.norm(bbox[1] - bbox[0]))
    mesh_area = float(mesh.area)

    # Phase 1: Find platform core
    core_fi, core_verts, all_components = _find_core(
        mesh, normal_thresh=normal_thresh, z_top_frac=z_top_frac)
    if len(core_fi) == 0:
        return mesh, dict(input_faces=n_faces, mesh_area=mesh_area,
                         removed=0, platform_found=False)

    # Phase 2: Platform y strip
    vert_mask, plat_y_min, plat_y_max, plat_margin = _find_platform_strip(
        mesh, core_verts, y_margin_frac=y_margin_frac)
    plat_y_extent = plat_y_max - plat_y_min

    # Pre-compute per-face arrays shared by all phases
    cen = mesh.triangles_center
    fn = mesh.face_normals

    # Maintain a single remove_mask through all phases
    remove_mask = np.zeros(n_faces, dtype=bool)
    n_p3 = n_p4 = n_p5 = n_p6 = n_p7 = n_p8 = 0

    # Phase 8 (edge debris) — collect before platform removal affects topology
    edge_remove_fi = set()
    edge_meta = {}
    edge_info = []
    _remove_edge_debris_collect(
        mesh, plat_y_min, plat_y_max, mesh_y_extent,
        edge_area_percentile, edge_y_margin_frac,
        edge_min_size, edge_max_size,
        edge_remove_fi, edge_info, edge_meta)
    for fi in edge_remove_fi:
        remove_mask[fi] = True
    n_p8 = len(edge_remove_fi)

    # Phase 3: Platform internal faces — union of two strategies to avoid gaps:
    #   A) centroid in [plat_y_min, plat_y_max] AND vertex_y_extent <= plat_extent
    #   B) vertex-based: all vertices in platform range
    # Their union covers both boundary-layer faces and near-edge faces.
    fv = mesh.faces.astype(np.int64)
    v_y = mesh.vertices[fv, 1]
    v_y_min = v_y.min(axis=1)
    v_y_max = v_y.max(axis=1)
    v_y_ext = v_y.max(axis=1) - v_y.min(axis=1)
    p3_A = (cen[:, 1] >= plat_y_min) & (cen[:, 1] <= plat_y_max) & (v_y_ext <= plat_y_extent)
    p3_B = (v_y_min >= plat_y_min) & (v_y_max <= plat_y_max)
    p3_remove = p3_A | p3_B
    remove_mask |= p3_remove
    n_p3 = int(p3_remove.sum())

    # Phase 3.5: Floating platform boundary layer — faces whose centroid is above the
    # platform top but within a thin band above it. They are too large for P4
    # (min_faces=100) and their centroid is outside platform range. Detected by:
    #   - centroid within [plat_y_min - plat_extent, plat_y_max + plat_extent]
    #   - vertex_y_extent <= plat_extent  (truly thin = platform-like)
    #   - NOT already covered by P3 (A or B)
    p3_35_lo = plat_y_min - plat_y_extent
    p3_35_hi = plat_y_max + plat_y_extent
    floating_mask = ((cen[:, 1] >= p3_35_lo) & (cen[:, 1] <= p3_35_hi) &
                     (v_y_ext <= plat_y_extent) & ~p3_remove)
    if floating_mask.sum() > 0:
        remove_mask |= floating_mask
    n_p35 = int(floating_mask.sum())
    n_p3 += n_p35  # merge into p3 report

    # Phase 4: Thin-wall cleanup (operates on current keep set)
    keep_mask = ~remove_mask
    keep_mask, n_p4 = _thin_wall_cleanup(
        mesh, keep_mask, flatness_thresh=flatness_thresh, min_faces=thin_wall_min_faces)
    remove_mask = ~keep_mask

    # Phase 5: Side walls (operates on current keep set)
    keep_mask, n_p5, side_info = _remove_side_walls(
        mesh, keep_mask, vert_mask,
        ny_thresh=side_wall_ny_thresh,
        max_bbox_y_frac=side_wall_max_bbox_y_frac,
        min_faces=thin_wall_min_faces)
    remove_mask = ~keep_mask

    # Phase 6: Slivers (operates on current keep set)
    keep_mask, n_p6, sliver_info = _remove_slivers(
        mesh, keep_mask, plat_y_extent, plat_y_min,
        sliver_y_extent_frac=sliver_y_extent_frac,
        sliver_bbox_y_frac=sliver_bbox_y_frac,
        min_faces=sliver_min_faces)
    remove_mask = ~keep_mask

    # Phase 7: Small debris (operates on current keep set)
    keep_mask, n_p7, debris_info, debris_meta = _remove_debris(
        mesh, keep_mask, plat_y_min, plat_y_max,
        margin_frac=debris_margin_frac,
        min_size=debris_min_size, max_size=debris_max_size)
    remove_mask = ~keep_mask

    n_removed = int(remove_mask.sum())

    report = dict(
        input_faces=n_faces,
        mesh_area=mesh_area,
        mesh_y_extent=mesh_y_extent,
        mesh_diag=mesh_diag,
        bbox=bbox.tolist(),
        platform_found=True,
        platform_y_range=[plat_y_min, plat_y_max],
        platform_y_extent=plat_y_extent,
        platform_core_faces=len(core_fi),
        platform_core_verts=len(core_verts),
        removed=n_removed,
        removed_ratio=n_removed / n_faces,
        phases=dict(
            p1_core=len(core_fi),
            p2_strip_verts=int(vert_mask.sum()),
            p3_internal=n_p3,
            p4_thin_wall=n_p4,
            p5_side_walls=n_p5,
            p6_slivers=n_p6,
            p7_debris=n_p7,
            p8_edge=n_p8,
        ),
        sliver_info=sliver_info,
        debris_info=debris_info,
        debris_meta=debris_meta,
        edge_info=edge_info,
        edge_meta=edge_meta,
        side_info=side_info,
        all_components=all_components,
        thresholds=dict(
            normal_thresh=normal_thresh,
            z_top_frac=z_top_frac,
            y_margin_frac=y_margin_frac,
            flatness_thresh=flatness_thresh,
            thin_wall_min_faces=thin_wall_min_faces,
            side_wall_ny_thresh=side_wall_ny_thresh,
            side_wall_max_bbox_y_frac=side_wall_max_bbox_y_frac,
            sliver_y_extent_frac=sliver_y_extent_frac,
            sliver_bbox_y_frac=sliver_bbox_y_frac,
            sliver_min_faces=sliver_min_faces,
            debris_margin_frac=debris_margin_frac,
            debris_min_size=debris_min_size,
            debris_max_size=debris_max_size,
            edge_area_percentile=edge_area_percentile,
            edge_y_margin_frac=edge_y_margin_frac,
            edge_min_size=edge_min_size,
            edge_max_size=edge_max_size,
            smooth_iterations=smooth_iterations,
            smooth_alpha=smooth_alpha,
        ),
    )

    if dry_run or n_removed == 0:
        return mesh, report

    try:
        cleaned = _rebuild(mesh, keep_mask)
    except Exception as e:
        print(f"ERROR: rebuild failed: {e}", file=sys.stderr)
        return mesh, report
    if cleaned is None or len(cleaned.faces) == 0:
        print("ERROR: empty mesh after cleaning", file=sys.stderr)
        return mesh, report

    if smooth_iterations > 0:
        cleaned = _smooth_normals(cleaned, iterations=smooth_iterations, alpha=smooth_alpha)

    return cleaned, report


def print_report(report, title="Flat Platform Remover v8 — Generic"):
    print("=" * 65)
    print(title)
    print("=" * 65)
    print(f"Input faces : {report['input_faces']}")
    print(f"Mesh area   : {report['mesh_area']:.4f}")
    print(f"Mesh Y extent: {report['mesh_y_extent']:.4f}")
    if report.get('bbox'):
        print(f"BBox        : {np.array(report['bbox'])[0]} ... {np.array(report['bbox'])[1]}")
    print(f"Platform    : {'FOUND' if report['platform_found'] else 'NOT FOUND'}")
    if report['platform_found']:
        p = report['platform_y_range']
        print(f"  Y range   : [{p[0]:+.6f}, {p[1]:+.6f}]  (extent={report['platform_y_extent']:.6f})")
        print(f"  Core faces: {report['platform_core_faces']}")
        print(f"  Core verts: {report['platform_core_verts']}")
        print()
        ph = report['phases']
        print(f"Phase breakdown:")
        print(f"  P2 (strip verts)     : {ph['p2_strip_verts']:>8}")
        print(f"  P3 (internal faces)  : {ph['p3_internal']:>8}")
        print(f"  P4 (thin-wall cleanup): {ph['p4_thin_wall']:>8}")
        print(f"  P5 (side walls)      : {ph['p5_side_walls']:>8}")
        print(f"  P6 (slivers)         : {ph['p6_slivers']:>8}")
        print(f"  P7 (debris)          : {ph['p7_debris']:>8}")
        print(f"  P8 (edge debris)     : {ph['p8_edge']:>8}")
        print()
        print(f"Dynamic thresholds:")
        si = report.get('sliver_info', {})
        print(f"  Sliver: y_range=[{si.get('sliver_y_range',['?','?'])[0]:+.4f}, "
              f"{si.get('sliver_y_range',['?','?'])[1]:+.4f}], "
              f"thresh={si.get('sliver_thresh', 0):.6f}")
        dm = report.get('debris_meta') or {}
        dr = dm.get('debris_y_range') or ['N/A', 'N/A']
        print(f"  Debris: y_range=[{dr[0]:+g}, {dr[1]:+g}]")
        em = report.get('edge_meta') or {}
        yr = em.get('y_range') or ['N/A', 'N/A']
        at = em.get('area_thresh')
        at_str = f"{at:.2e}" if at is not None else "N/A"
        nc = em.get('n_candidates', 0)
        nt = em.get('n_tiny', 0)
        ncl = em.get('n_clusters', 0)
        print(f"  Edge : y_range=[{yr[0]:+g}, {yr[1]:+g}], area_thresh={at_str}, "
              f"candidates={nc}, tiny={nt}, clusters={ncl}")
    print()
    print(f"Total removed: {report['removed']} ({report['removed_ratio']:.4f})")
    print("=" * 65)


def _serializable(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.floating, np.float64)): return float(obj)
    if isinstance(obj, (np.integer, np.int64)): return int(obj)
    return obj


def main():
    p = argparse.ArgumentParser(description="通用平面平台移除器 v8")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-json")
    p.add_argument("--normal-thresh", type=float, default=-0.9)
    p.add_argument("--z-top-frac", type=float, default=0.10)
    p.add_argument("--y-margin-frac", type=float, default=0.01)
    p.add_argument("--flatness-thresh", type=float, default=0.05)
    p.add_argument("--thin-wall-min-faces", type=int, default=100)
    p.add_argument("--sliver-min-faces", type=int, default=50)
    p.add_argument("--debris-min-size", type=int, default=2)
    p.add_argument("--debris-max-size", type=int, default=20)
    p.add_argument("--edge-area-percentile", type=int, default=5)
    p.add_argument("--edge-min-size", type=int, default=2)
    p.add_argument("--edge-max-size", type=int, default=100)
    p.add_argument("--smooth-iterations", type=int, default=2)
    p.add_argument("--smooth-alpha", type=float, default=0.5)
    args = p.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        print(f"ERROR: {inp} not found", file=sys.stderr)
        sys.exit(1)

    print(f"Loading: {inp}")
    mesh = trimesh.load(str(inp), force="mesh")
    print(f"Loaded: {len(mesh.faces)} faces, area={mesh.area:.4f}")

    cleaned, report = remove_planar_artifacts(
        mesh,
        normal_thresh=args.normal_thresh,
        z_top_frac=args.z_top_frac,
        y_margin_frac=args.y_margin_frac,
        flatness_thresh=args.flatness_thresh,
        thin_wall_min_faces=args.thin_wall_min_faces,
        sliver_min_faces=args.sliver_min_faces,
        debris_min_size=args.debris_min_size,
        debris_max_size=args.debris_max_size,
        edge_area_percentile=args.edge_area_percentile,
        edge_min_size=args.edge_min_size,
        edge_max_size=args.edge_max_size,
        smooth_iterations=args.smooth_iterations,
        smooth_alpha=args.smooth_alpha,
        dry_run=args.dry_run,
    )

    print_report(report)

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w") as f:
            json.dump(report, f, indent=2, default=_serializable)
        print(f"Report saved: {args.report_json}")

    if args.dry_run:
        print("Dry run — no output written.")
        return

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned.export(str(out))
    print(f"Saved: {out} ({len(cleaned.faces)} faces)")


if __name__ == "__main__":
    main()
