#!/usr/bin/env python3
"""
Flat Platform Remover v7 - 基于 y-strip + slab side-wall detection + zero-thickness sliver removal + debris cleanup + normal smoothing

核心设计:
  Phase 1: 用 flatness 检测找到平台核心（face-adjacency 连通分量中
           flatness = min_axis / max_axis 最小的组件）
  Phase 2: 从核心提取 y 范围（核心顶点的 y 最小~最大值 + 小 margin）
  Phase 3: 删除所有"三个顶点都在该 y 范围"的面（覆盖顶面 + 斜壁）
  Phase 4: Thin-wall cleanup（删除残留 thin-wall 分量）
  Phase 5: 检测 platform side walls（|ny|>0.7 + 有顶点在 y-strip 内）
  **Phase 6 (NEW)**: 删除零厚度 sliver 面
           - 平台被删除后，顶层边界产生极薄三角形（face_y_ext < 0.0005mm）
           - 这些 sliver 面 centroid y ∈ [-0.218, -0.213]（平台 y 范围）
           - 形成 bbox_y < 0.002 的薄壳连通分量，必须删除
  **Phase 7 (NEW)**: 删除小碎片（< 10 面连通分量）+ 法线平滑

关键优势:
  - v5 漏掉了平台顶面被删除后的边界"零厚度"sliver
  - Phase 6 通过 face_y_extent 检测并删除这些几乎无厚度的三角形
  - Phase 7 清理残留的微小碎片，并对全局面进行法线平滑
  - 使用 centroid y 范围约束确保不误删物体表面

用法:
    python remove_planar_artifacts_v5.py input.glb output.glb [--dry-run] [--report-json path]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components


# ============================================================
#  Helpers
# ============================================================

def _verts_in_range(faces, vert_mask):
    """Check which faces have ALL vertices within vert_mask."""
    fv = faces.astype(np.int64)
    v0_in = vert_mask[fv[:, 0]]
    v1_in = vert_mask[fv[:, 1]]
    v2_in = vert_mask[fv[:, 2]]
    return v0_in & v1_in & v2_in


def _find_core_by_flatness(mesh, normal_thresh=-0.9, z_top_frac=0.10, min_faces=10):
    """找 flatness 最小的大面积连通组件作为平台核心。"""
    n_faces = len(mesh.faces)
    fn = mesh.face_normals
    centroids = mesh.triangles_center
    areas = mesh.area_faces
    adj = np.asarray(mesh.face_adjacency)
    faces = mesh.faces
    bbox = mesh.bounds

    bottom_z = bbox[0, 2]
    z_top = bottom_z + z_top_frac

    candidates = (fn[:, 2] < normal_thresh) & (centroids[:, 2] < z_top)
    c_idx = np.where(candidates)[0]
    if len(c_idx) < min_faces:
        return np.array([], dtype=int), np.array([], dtype=int), []

    ca, cb = adj[:, 0], adj[:, 1]
    c_a_in = np.isin(ca, c_idx)
    c_b_in = np.isin(cb, c_idx)
    c_both = c_a_in & c_b_in

    e_a = adj[c_both, 0]
    e_b = adj[c_both, 1]
    idx_map = np.full(n_faces, -1, dtype=int)
    idx_map[c_idx] = np.arange(len(c_idx))
    compact = np.vstack([idx_map[e_a], idx_map[e_b]]).T
    g = sparse.csr_matrix(
        (np.ones(len(compact), dtype=np.float32), (compact[:, 0], compact[:, 1])),
        shape=(len(c_idx), len(c_idx)))
    n_comp, labels = connected_components(g, directed=False)
    comp_sizes = np.bincount(labels, minlength=n_comp)

    component_info = []
    for ci in range(n_comp):
        cfaces = c_idx[np.where(labels == ci)[0]]
        careas = areas[cfaces].sum()

        all_v = set()
        for fi in cfaces:
            all_v.update(int(v) for v in faces[fi])
        all_v_arr = np.array(list(all_v))
        pts = mesh.vertices[all_v_arr]
        v_bbox = pts.max(axis=0) - pts.min(axis=0)
        sorted_bbox = sorted(v_bbox)
        flatness = sorted_bbox[0] / (sorted_bbox[2] + 1e-12)
        aspect = sorted_bbox[2] / (sorted_bbox[0] + 1e-12)

        info = dict(
            ci=ci, n_faces=len(cfaces), area=careas,
            v_bbox=v_bbox.tolist(), flatness=flatness, aspect=aspect,
            z_min=centroids[cfaces, 2].min(), z_max=centroids[cfaces, 2].max(),
            face_indices=cfaces.tolist(),
        )
        component_info.append(info)

    valid = [c for c in component_info if c["n_faces"] >= min_faces]
    if not valid:
        return np.array([], dtype=int), np.array([], dtype=int), component_info

    best = min(valid, key=lambda c: c["flatness"])
    core_faces = np.array(best["face_indices"], dtype=int)

    core_v = set()
    for fi in core_faces:
        core_v.update(int(v) for v in faces[fi])
    core_verts = np.array(list(core_v))

    return core_faces, core_verts, component_info


def _find_platform_by_y_strip(mesh, core_verts, y_margin=0.002):
    """用核心顶点的 y 范围找到平台。"""
    all_y = mesh.vertices[:, 1]
    core_y_min = all_y[core_verts].min()
    core_y_max = all_y[core_verts].max()

    y_min = core_y_min - y_margin
    y_max = core_y_max + y_margin

    vert_mask = (all_y >= y_min) & (all_y <= y_max)
    return vert_mask, float(y_min), float(y_max)


def _thin_wall_cleanup(mesh, keep_mask, flatness_thresh=0.05, min_faces=100):
    """删除保留 mesh 中极扁平的连通分量（残留平台碎块）。"""
    n_faces = len(mesh.faces)
    adj = np.asarray(mesh.face_adjacency)
    faces = mesh.faces

    keep_indices = np.where(keep_mask)[0]
    if len(keep_indices) < 2:
        return keep_mask, 0

    idx_map = np.full(n_faces, -1, dtype=int)
    idx_map[keep_indices] = np.arange(len(keep_indices))

    ka = adj[keep_mask[adj[:, 0]] & keep_mask[adj[:, 1]]]
    compact_ka = idx_map[ka]
    n_keep = len(keep_indices)

    g = sparse.csr_matrix(
        (np.ones(len(compact_ka), dtype=np.float32), (compact_ka[:, 0], compact_ka[:, 1])),
        shape=(n_keep, n_keep))
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels, minlength=n_keep)

    to_remove_local = np.zeros(n_keep, dtype=bool)
    n_removed = 0

    for ci in range(n_keep):
        sz = int(sizes[ci])
        if sz < min_faces:
            continue
        orig_idx = keep_indices[np.where(labels == ci)[0]]

        all_v = set()
        for fi in orig_idx:
            all_v.update(int(v) for v in faces[fi])
        pts = mesh.vertices[np.array(list(all_v))]
        v_bbox = pts.max(axis=0) - pts.min(axis=0)
        sorted_bbox = sorted(v_bbox)
        flatness = sorted_bbox[0] / (sorted_bbox[2] + 1e-12)
        aspect = sorted_bbox[2] / (sorted_bbox[0] + 1e-12)

        if flatness < flatness_thresh and aspect > 15:
            to_remove_local[ci] = True
            n_removed += sz

    final_keep = keep_mask.copy()
    for ci in range(n_keep):
        if to_remove_local[ci]:
            final_keep[keep_indices[np.where(labels == ci)[0]]] = False

    return final_keep, n_removed


def _remove_platform_side_walls(mesh, keep_mask, vert_mask, y_lo, y_hi,
                                  ny_thresh=0.7, max_bbox_y=0.005, min_faces=100):
    """Phase 5: 检测并删除 platform side walls.

    平台侧壁的特征：
      - 法线方向沿 ±Y (|ny| > ny_thresh)
      - 至少有一个顶点在 y-strip 内
      - bbox_y 极小（薄壁）
      - centroid_z 跨越物体整个 z 范围（从 -1 到 +1）

    这些面不在 y-strip 内（vertices 部分在 strip 外），所以 Phase 3 没删掉，
    但它们是平台结构的侧壁，必须删除。
    """
    n_faces = len(mesh.faces)
    fn = mesh.face_normals
    cen = mesh.triangles_center
    verts = mesh.vertices
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)

    y_normal = np.abs(fn[:, 1]) > ny_thresh
    has_strip_vert = np.zeros(n_faces, dtype=bool)
    for fi in range(n_faces):
        if not keep_mask[fi]:
            continue
        fv_idx = faces[fi]
        if any(vert_mask[v] for v in fv_idx):
            has_strip_vert[fi] = True

    candidates = y_normal & has_strip_vert & keep_mask
    cand_idx = np.where(candidates)[0]
    if len(cand_idx) < min_faces:
        return keep_mask, 0, []

    idx_map = np.full(n_faces, -1, dtype=int)
    idx_map[cand_idx] = np.arange(len(cand_idx))
    ka = adj[candidates[adj[:, 0]] & candidates[adj[:, 1]]]
    ka_c = np.vstack([idx_map[ka[:, 0]], idx_map[ka[:, 1]]]).T
    ka_c = ka_c[ka_c[:, 0] >= 0]

    g = sparse.csr_matrix(
        (np.ones(len(ka_c), dtype=np.float32), (ka_c[:, 0], ka_c[:, 1])),
        shape=(len(cand_idx), len(cand_idx)))
    n_comp, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels, minlength=n_comp)

    new_keep = keep_mask.copy()
    n_removed = 0
    removed_info = []

    bbox_z = mesh.bounds[1, 2] - mesh.bounds[0, 2]

    for ci in range(n_comp):
        sz = int(sizes[ci])
        if sz < min_faces:
            continue
        fi_arr = cand_idx[np.where(labels == ci)[0]]

        all_v = set()
        for fi in fi_arr:
            all_v.update(int(v) for v in faces[fi])
        pts = verts[np.array(list(all_v))]
        v_bbox = pts.max(axis=0) - pts.min(axis=0)
        sorted_bbox = sorted(v_bbox)

        bbox_y = v_bbox[1]
        cz_min = pts[:, 2].min()
        cz_max = pts[:, 2].max()
        cz_span = cz_max - cz_min

        # 平台侧壁判定：
        # - bbox_y 极小 (≤max_bbox_y)
        # - centroid_z 跨越物体 z 范围（cz_span > bbox_z * 0.95）
        is_platform_side = (bbox_y <= max_bbox_y) and (cz_span > bbox_z * 0.95)

        if is_platform_side:
            for fi in fi_arr:
                new_keep[fi] = False
            n_removed += sz
            removed_info.append(dict(
                ci=ci, n_faces=sz, bbox=v_bbox.tolist(),
                bbox_y=bbox_y, cz_span=cz_span,
            ))

    return new_keep, n_removed, removed_info


def _remove_sliver_faces(mesh, keep_mask, y_min, y_max,
                          sliver_thresh=0.0005,
                          sliver_y_min=-0.218,
                          sliver_y_max=-0.213,
                          min_faces=100):
    """Phase 6: 删除零厚度 sliver 面。

    平台被 Phase 3-5 删除后，在平台 y 范围附近会残留极薄三角形
    （face_y_extent < sliver_thresh）。这些面形成薄壳分量，渲染时可见。

    判定条件：
      - face_y_extent < sliver_thresh（顶点 y 范围极小）
      - centroid y ∈ [sliver_y_min, sliver_y_max]（在平台 y 范围附近）
      - 形成连通分量，bbox_y < 0.002（极薄壳）

    注意：这会破坏 mesh 的 watertight 性质（产生空洞）。
    如需修复，可后续使用 trimesh 的 fill_holes() 或类似方法。
    """
    n_faces = len(mesh.faces)
    fn = mesh.face_normals
    cen = mesh.triangles_center
    verts = mesh.vertices
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)

    # Compute face y-extent (max y - min y of its 3 vertices)
    fv = faces.astype(np.int64)
    v_y = verts[fv, 1]
    face_y_extent = v_y.max(axis=1) - v_y.min(axis=1)

    # Sliver zone: centroid y in range AND face_y_extent < threshold
    in_sliver_y = (cen[:, 1] >= sliver_y_min) & (cen[:, 1] <= sliver_y_max)
    is_sliver = in_sliver_y & (face_y_extent < sliver_thresh) & keep_mask

    cand_idx = np.where(is_sliver)[0]
    if len(cand_idx) < min_faces:
        return keep_mask, 0

    # Find connected components among sliver faces
    idx_map = np.full(n_faces, -1, dtype=int)
    idx_map[cand_idx] = np.arange(len(cand_idx))
    ka = adj[is_sliver[adj[:, 0]] & is_sliver[adj[:, 1]]]
    ka_c = np.vstack([idx_map[ka[:, 0]], idx_map[ka[:, 1]]]).T
    ka_c = ka_c[ka_c[:, 0] >= 0]
    g = sparse.csr_matrix(
        (np.ones(len(ka_c), dtype=np.float32), (ka_c[:, 0], ka_c[:, 1])),
        shape=(len(cand_idx), len(cand_idx)))
    n_comp, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels, minlength=n_comp)

    new_keep = keep_mask.copy()
    n_removed = 0

    for ci in range(n_comp):
        sz = int(sizes[ci])
        if sz < min_faces:
            continue
        fi_arr = cand_idx[np.where(labels == ci)[0]]

        all_v = set()
        for fi in fi_arr:
            all_v.update(int(v) for v in faces[fi])
        pts = verts[np.array(list(all_v))]
        v_bbox = pts.max(axis=0) - pts.min(axis=0)

        # Platform sliver: bbox_y is the smallest axis AND very small (< 0.002)
        sorted_bbox = sorted(v_bbox)
        bbox_y = v_bbox[1]
        if sorted_bbox[0] == bbox_y and bbox_y < 0.002:
            for fi in fi_arr:
                new_keep[fi] = False
            n_removed += sz

    return new_keep, n_removed


def _analyze_components(mesh, keep_mask):
    """分析保留 mesh 的连通分量。"""
    n_faces = len(mesh.faces)
    adj = np.asarray(mesh.face_adjacency)
    faces = mesh.faces

    keep_indices = np.where(keep_mask)[0]
    if len(keep_indices) < 2:
        return []

    idx_map = np.full(n_faces, -1, dtype=int)
    idx_map[keep_indices] = np.arange(len(keep_indices))

    ka = adj[keep_mask[adj[:, 0]] & keep_mask[adj[:, 1]]]
    compact_ka = idx_map[ka]
    n_keep = len(keep_indices)

    g = sparse.csr_matrix(
        (np.ones(len(compact_ka), dtype=np.float32), (compact_ka[:, 0], compact_ka[:, 1])),
        shape=(n_keep, n_keep))
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels, minlength=n_keep)

    components = []
    for ci in range(n_keep):
        sz = int(sizes[ci])
        if sz < 10:
            continue
        orig_idx = keep_indices[np.where(labels == ci)[0]]
        all_v = set()
        for fi in orig_idx:
            all_v.update(int(v) for v in faces[fi])
        pts = mesh.vertices[np.array(list(all_v))]
        v_bbox = pts.max(axis=0) - pts.min(axis=0)
        sorted_bbox = sorted(v_bbox)
        flatness = sorted_bbox[0] / (sorted_bbox[2] + 1e-12)
        aspect = sorted_bbox[2] / (sorted_bbox[0] + 1e-12)
        components.append(dict(
            n_faces=sz,
            flatness=flatness, aspect=aspect,
            bbox=v_bbox.tolist(),
        ))
    return components


# ============================================================
#  主流程
# ============================================================

def remove_planar_artifacts(mesh,
                            normal_thresh=-0.9,
                            z_top_frac=0.10,
                            y_margin=0.002,
                            flatness_thresh=0.05,
                            thin_wall_min_faces=100,
                            side_wall_ny_thresh=0.7,
                            side_wall_max_bbox_y=0.005,
                            sliver_thresh=0.0005,
                            sliver_y_min=-0.218,
                            sliver_y_max=-0.213,
                            smooth_iters=0,
                            smooth_strength=0.5,
                            dry_run=False):
    """移除 mesh 中的大块平面伪影 (v7 - adds debris cleanup + normal smoothing).

    Parameters
    ----------
    mesh : trimesh.Trimesh
    normal_thresh : 法向 z 分量阈值（默认 -0.9）
    z_top_frac : bbox_bottom 之上多少比例用于找平台核心
    y_margin : y 范围 margin（默认 0.002）
    flatness_thresh : thin-wall flatness 阈值
    thin_wall_min_faces : thin-wall 最小面数
    side_wall_ny_thresh : 平台侧壁 ny 阈值
    side_wall_max_bbox_y : 平台侧壁 bbox_y 上限
    sliver_thresh : sliver 面 vertex y-extent 阈值
    sliver_y_min : sliver centroid y 下界
    sliver_y_max : sliver centroid y 上界
    dry_run : 只输出报告，不修改 mesh
    """
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return mesh, dict(input_faces=0, removed=0)

    mesh_area = float(mesh.area)
    bbox = mesh.bounds
    bbox_diag = float(np.linalg.norm(bbox[1] - bbox[0]))
    mesh_y_extent = float(bbox[1, 1] - bbox[0, 1])

    # Phase 1
    core_faces, core_verts, all_components = _find_core_by_flatness(
        mesh, normal_thresh=normal_thresh, z_top_frac=z_top_frac)

    if len(core_faces) == 0:
        report = dict(input_faces=n_faces, mesh_area=mesh_area, bbox_diag=bbox_diag,
                      removed=0, platform_found=False)
        return mesh, report

    # Phase 2
    vert_mask, y_min, y_max = _find_platform_by_y_strip(
        mesh, core_verts, y_margin=y_margin)

    # Phase 3
    to_remove_phase3 = _verts_in_range(mesh.faces, vert_mask)
    n_phase3 = int(to_remove_phase3.sum())

    keep_mask = ~to_remove_phase3

    # Phase 4
    keep_mask, n_phase4 = _thin_wall_cleanup(
        mesh, keep_mask, flatness_thresh=flatness_thresh, min_faces=thin_wall_min_faces)

    # Phase 5
    keep_mask, n_phase5, side_walls_info = _remove_platform_side_walls(
        mesh, keep_mask, vert_mask, y_min, y_max,
        ny_thresh=side_wall_ny_thresh,
        max_bbox_y=side_wall_max_bbox_y,
        min_faces=thin_wall_min_faces)

    # Phase 6: Remove zero-thickness sliver faces
    keep_mask, n_phase6 = _remove_sliver_faces(
        mesh, keep_mask, y_min, y_max,
        sliver_thresh=sliver_thresh,
        sliver_y_min=sliver_y_min,
        sliver_y_max=sliver_y_max)

    # Phase 7: Remove small isolated debris fragments (2-10 face components)
    n_phase7 = 0
    adj = np.asarray(mesh.face_adjacency)
    g = sparse.csr_matrix(
        (np.ones(len(adj), dtype=np.float32), (adj[:, 0], adj[:, 1])),
        shape=(n_faces, n_faces))
    _, debris_lbl = connected_components(g, directed=False)
    debris_sizes = np.bincount(debris_lbl, minlength=n_faces)
    debris_mask = np.ones(n_faces, dtype=bool)
    for ci in range(n_faces):
        if debris_sizes[ci] < 10:
            debris_mask[debris_lbl == ci] = False
            n_phase7 += int(debris_sizes[ci])
    keep_mask &= debris_mask

    to_remove = ~keep_mask
    n_removed = int(to_remove.sum())

    kept_components = _analyze_components(mesh, keep_mask)

    core_y_extent = float(mesh.vertices[core_verts, 1].max() -
                          mesh.vertices[core_verts, 1].min())

    report = dict(
        input_faces=n_faces,
        mesh_area=mesh_area,
        bbox_diag=bbox_diag,
        mesh_y_extent=mesh_y_extent,
        bbox=bbox.tolist(),
        platform_found=True,
        platform_core_faces=len(core_faces),
        platform_core_verts=len(core_verts),
        platform_y_range=[y_min, y_max],
        platform_y_extent=core_y_extent,
        platform_y_to_mesh_ratio=core_y_extent / (mesh_y_extent + 1e-12),
        removed=n_removed,
        removed_ratio=n_removed / n_faces,
        kept_components=len([c for c in kept_components if c['n_faces'] >= 100]),
        kept_components_detail=kept_components,
        phases=dict(
            phase1_core_faces=len(core_faces),
            phase2_y_strip_verts=int(vert_mask.sum()),
            phase3_y_strip_faces=n_phase3,
            phase4_cleanup=n_phase4,
            phase5_side_walls=n_phase5,
            phase6_sliver=n_phase6,
            phase7_debris=n_phase7,
        ),
        side_walls_info=side_walls_info,
        thresholds=dict(
            normal_thresh=normal_thresh, z_top_frac=z_top_frac,
            y_margin=y_margin, flatness_thresh=flatness_thresh,
            thin_wall_min_faces=thin_wall_min_faces,
            side_wall_ny_thresh=side_wall_ny_thresh,
            side_wall_max_bbox_y=side_wall_max_bbox_y,
        ),
        components=all_components,
    )

    if dry_run or n_removed == 0:
        return mesh, report

    try:
        cleaned = _rebuild_mesh(mesh, keep_mask)
    except Exception as e:
        print(f"ERROR: rebuild failed: {e}", file=sys.stderr)
        return mesh, report
    if cleaned is None or len(cleaned.faces) == 0:
        print("ERROR: cleaning resulted in empty mesh", file=sys.stderr)
        return mesh, report

    # Apply normal smoothing
    if smooth_iters > 0:
        cleaned = _smooth_face_normals(cleaned, iterations=smooth_iters, strength=smooth_strength)
        report["smoothed"] = True
        report["smooth_iters"] = smooth_iters
        report["smooth_strength"] = smooth_strength

    return cleaned, report


def _smooth_face_normals(mesh, iterations=2, strength=0.5):
    """Umbrella Laplacian smooth face normals.

    Each face normal is replaced by the area-weighted average of its
    vertex normals (vertex normal = average of incident face normals).
    Iteratively blended with original normals.
    """
    verts = mesh.vertices
    faces = mesh.faces
    n_v = len(verts)
    n_f = len(faces)
    fn = mesh.face_normals.copy()
    areas = mesh.area_faces

    for it in range(iterations):
        vert_n = np.zeros((n_v, 3), dtype=np.float64)
        for fi in range(n_f):
            n = fn[fi]
            w = areas[fi]
            for v in faces[fi]:
                vert_n[v] += n * w

        norms = np.linalg.norm(vert_n, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        vert_n /= norms

        new_fn = np.zeros((n_f, 3), dtype=np.float64)
        for fi in range(n_f):
            n_sum = vert_n[faces[fi, 0]] + vert_n[faces[fi, 1]] + vert_n[faces[fi, 2]]
            n_sum /= 3.0
            ln = np.linalg.norm(n_sum)
            if ln > 1e-12:
                n_sum /= ln
            new_fn[fi] = n_sum

        fn = (1 - strength) * fn + strength * new_fn
        norms = np.linalg.norm(fn, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        fn /= norms

    mesh.face_normals = fn
    return mesh


def _rebuild_mesh(mesh, keep_mask):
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


def print_report(report, title="Flat Platform Remover v6"):
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Input faces: {report['input_faces']}")
    print(f"Mesh area: {report['mesh_area']:.4f}")
    print(f"Mesh Y extent: {report['mesh_y_extent']:.4f}")
    if report.get('bbox'):
        print(f"BBox: {np.array(report['bbox'])[0]} ... {np.array(report['bbox'])[1]}")
    print(f"Platform found: {report['platform_found']}")
    if report['platform_found']:
        print(f"  Platform Y range: [{report['platform_y_range'][0]:.6f}, {report['platform_y_range'][1]:.6f}]")
        print(f"  Platform Y extent: {report['platform_y_extent']:.6f}")
        print(f"  Platform Y / Mesh Y: {report['platform_y_to_mesh_ratio']:.6f}")
        print(f"  Core faces (Phase 1): {report['platform_core_faces']}")
        print(f"  Core verts (Phase 1): {report['platform_core_verts']}")
        print(f"  Y-strip verts (Phase 2): {report['phases']['phase2_y_strip_verts']}")
        print(f"  Removed by y-strip (Phase 3): {report['phases']['phase3_y_strip_faces']}")
        print(f"  Removed by cleanup (Phase 4): {report['phases']['phase4_cleanup']}")
        print(f"  Removed by side walls (Phase 5): {report['phases']['phase5_side_walls']}")
        print(f"  Removed by sliver (Phase 6): {report['phases'].get('phase6_sliver', 0)}")
        print(f"  Removed by debris cleanup (Phase 7): {report['phases'].get('phase7_debris', 0)}")
    if report.get('smoothed'):
        print(f"Normal smoothing: {report['smooth_iters']} iters, strength={report['smooth_strength']}")
    print(f"Kept components (large): {report.get('kept_components', 0)}")
    print(f"Total removed: {report['removed']} ({report['removed_ratio']:.4f})")
    print("Thresholds:")
    for k, v in report["thresholds"].items():
        print(f"  {k}: {v}")
    if report.get("side_walls_info"):
        print("-" * 60)
        print("Platform side walls found and removed:")
        for sw in report["side_walls_info"]:
            print(f"  {sw['n_faces']} faces, bbox_y={sw['bbox_y']:.4f}, cz_span={sw['cz_span']:.4f}, bbox={sw['bbox']}")
    if report.get("kept_components_detail"):
        print("-" * 60)
        print(f"{'Faces':>8} {'Flatness':>9} {'Aspect':>8}  {'BBox':>30}")
        for c in report["kept_components_detail"]:
            if c['n_faces'] < 100:
                continue
            bbox_str = f"[{c['bbox'][0]:.3f}, {c['bbox'][1]:.3f}, {c['bbox'][2]:.3f}]"
            print(f"{c['n_faces']:>8} {c['flatness']:>9.5f} {c['aspect']:>8.2f}  {bbox_str}")
    if report.get("components"):
        print("-" * 60)
        print(f"{'Flatness':>9} {'Aspect':>8} {'Faces':>7} {'Area':>10} {'Z_range':>20}")
        for c in sorted(report["components"], key=lambda x: x["flatness"])[:10]:
            z_str = f"[{c['z_min']:.3f}, {c['z_max']:.3f}]"
            print(f"{c['flatness']:>9.5f} {c['aspect']:>8.1f} "
                  f"{c['n_faces']:>7} {c['area']:>10.6f} {z_str:>20}")
    print("=" * 60)


def _make_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    return obj


def main():
    parser = argparse.ArgumentParser(
        description="移除生成式 GLB mesh 中的大块平面伪影 (v7 - adds debris cleanup + normal smoothing)")
    parser.add_argument("input", help="输入 mesh")
    parser.add_argument("output", help="输出 mesh")
    parser.add_argument("--normal-thresh", type=float, default=-0.9)
    parser.add_argument("--z-top-frac", type=float, default=0.10)
    parser.add_argument("--y-margin", type=float, default=0.002)
    parser.add_argument("--flatness-thresh", type=float, default=0.05)
    parser.add_argument("--thin-wall-min-faces", type=int, default=100)
    parser.add_argument("--side-wall-ny-thresh", type=float, default=0.7)
    parser.add_argument("--side-wall-max-bbox-y", type=float, default=0.005)
    parser.add_argument("--sliver-thresh", type=float, default=0.0005)
    parser.add_argument("--sliver-y-min", type=float, default=-0.218)
    parser.add_argument("--sliver-y-max", type=float, default=-0.213)
    parser.add_argument("--smooth-iters", type=int, default=0,
                        help="法线平滑迭代次数 (0=不平滑)")
    parser.add_argument("--smooth-strength", type=float, default=0.5,
                        help="法线平滑强度 (0-1)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-json", help="详细报告 JSON 输出路径")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        print(f"ERROR: {input_path} 不存在", file=sys.stderr)
        sys.exit(1)

    print(f"Loading: {input_path}")
    mesh = trimesh.load(str(input_path), force="mesh")
    print(f"Loaded: {len(mesh.faces)} faces, area={mesh.area:.4f}")

    cleaned, report = remove_planar_artifacts(
        mesh,
        normal_thresh=args.normal_thresh,
        z_top_frac=args.z_top_frac,
        y_margin=args.y_margin,
        flatness_thresh=args.flatness_thresh,
        thin_wall_min_faces=args.thin_wall_min_faces,
        side_wall_ny_thresh=args.side_wall_ny_thresh,
        side_wall_max_bbox_y=args.side_wall_max_bbox_y,
        sliver_thresh=args.sliver_thresh,
        sliver_y_min=args.sliver_y_min,
        sliver_y_max=args.sliver_y_max,
        smooth_iters=args.smooth_iters,
        smooth_strength=args.smooth_strength,
        dry_run=args.dry_run,
    )

    print_report(report, title=f"Report: {input_path.name}")

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w") as f:
            json.dump(report, f, indent=2, default=_make_serializable)
        print(f"Report saved: {args.report_json}")

    if args.dry_run:
        print("Dry run, no output written.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.export(str(output_path))
    print(f"Saved: {output_path} ({len(cleaned.faces)} faces)")


if __name__ == "__main__":
    main()
