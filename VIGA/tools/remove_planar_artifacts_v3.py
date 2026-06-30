#!/usr/bin/env python3
"""
Flat Platform Remover v3 - 基于顶点生长的平台检测与删除算法

核心设计:
  Phase 1: 找极薄扁平连通组件（平台核心），基于 face adjacency
  Phase 2: Vertex-based BFS 生长，覆盖外边缘的 vertex-connected faces
  Phase 3: 从 platform plane 投影距离过滤，保留严格在平台平面上的面

关键区别于 v2:
  - v2 用 face-adjacency BFS，外边缘与核心不是 face-adjacent 所以漏删
  - v3 用 vertex-adjacency BFS，通过 shared vertices 跨越外边缘
  - 用 platform plane 投影距离来精确识别属于平台的面

用法:
    python remove_planar_artifacts_v3.py input.glb output.glb [--dry-run] [--report-json path]
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components


# ============================================================
#  Helper: build vertex->faces lookup (one pass)
# ============================================================

def _build_v2f_lookup(faces, n_verts, n_faces):
    """Build vertex -> face indices lookup in one pass.

    Returns
    -------
    start_arr : np.ndarray (n_verts+1,)
        Cumulative counts (inclusive prefix sum)
    fidx_arr : np.ndarray (n_faces*3,)
        Flat array of face indices
    """
    counts = np.zeros(n_verts + 1, dtype=np.int64)
    for fi in range(n_faces):
        counts[faces[fi, 0]] += 1
        counts[faces[fi, 1]] += 1
        counts[faces[fi, 2]] += 1
    start = np.zeros(n_verts + 1, dtype=np.int64)
    start[1:] = np.cumsum(counts[:-1])
    flat = np.zeros(n_faces * 3, dtype=np.int64)
    pos = start.copy()
    for fi in range(n_faces):
        v0, v1, v2 = faces[fi]
        flat[pos[v0]] = fi; pos[v0] += 1
        flat[pos[v1]] = fi; pos[v1] += 1
        flat[pos[v2]] = fi; pos[v2] += 1
    return start, flat


# ============================================================
#  Phase 1: 找极薄扁平连通组件（平台核心）
# ============================================================

def _find_core_platform(mesh, normal_thresh=-0.9, z_top_frac=0.10, min_faces=10):
    """找水平朝下且位于 bbox bottom 附近的极薄扁平连通组件。

    Returns
    -------
    core_face_indices : np.ndarray
    component_info_list : list of dict
    """
    n_faces = len(mesh.faces)
    fn = mesh.face_normals
    centroids = mesh.triangles_center
    areas = mesh.area_faces
    adj = np.asarray(mesh.face_adjacency)
    faces = mesh.faces
    bbox = mesh.bounds

    bottom_z = bbox[0, 2]
    z_top = bottom_z + z_top_frac

    # 候选面
    candidates = (fn[:, 2] < normal_thresh) & (centroids[:, 2] < z_top)
    c_idx = np.where(candidates)[0]
    if len(c_idx) < 3:
        return np.array([], dtype=int), []

    # 连通聚类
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
        return np.array([], dtype=int), component_info

    best = min(valid, key=lambda c: c["flatness"])
    return np.array(best["face_indices"], dtype=int), component_info


# ============================================================
#  Phase 2: Vertex-based BFS Growth
# ============================================================

def _vertex_bfs_growth(mesh, core_faces, z_buffer=0.08):
    """从核心出发，通过 vertex adjacency 生长。

    生长条件：
      - 顶点在 core_z_max + z_buffer 范围内
      - 最终找到所有 share vertex with core 的 faces
    """
    n_faces = len(mesh.faces)
    n_verts = len(mesh.vertices)
    faces = mesh.faces
    all_z = mesh.vertices[:, 2]

    # Core vertices
    core_v_set = set()
    for fi in core_faces:
        core_v_set.update(int(v) for v in faces[fi])
    core_v = np.array(list(core_v_set))

    core_z_min = all_z[core_v].min()
    core_z_max = all_z[core_v].max()
    z_max_allowed = core_z_max + z_buffer

    # Build v->f lookup
    v2f_start, v2f_flat = _build_v2f_lookup(faces, n_verts, n_faces)

    # BFS on vertex graph
    visited = set(core_v.tolist())
    queue = list(core_v.tolist())
    head = 0
    while head < len(queue):
        v = queue[head]
        head += 1
        vs, ve = v2f_start[v], v2f_start[v + 1]
        for fi in v2f_flat[vs:ve]:
            for nb in faces[fi]:
                if nb not in visited:
                    nz = all_z[nb]
                    if nz <= z_max_allowed:
                        visited.add(nb)
                        queue.append(nb)

    # All faces sharing any visited vertex
    pv_set = set(visited)
    has_platform_vert = np.zeros(n_faces, dtype=bool)
    for fi in range(n_faces):
        fv = faces[fi]
        if fv[0] in pv_set or fv[1] in pv_set or fv[2] in pv_set:
            has_platform_vert[fi] = True

    return has_platform_vert, visited


# ============================================================
#  Phase 3: Plane-distance Filtering
# ============================================================

def _filter_by_plane_distance(mesh, candidate_mask, core_faces, z_margin=0.025, normal_thresh=-0.9):
    """从 platform plane 投影距离过滤候选面。

    Platform plane 由核心面的平均法向和质心定义。
    严格在平台上的面：投影距离 < z_margin AND 法向朝下。
    """
    fn = mesh.face_normals
    centroids = mesh.triangles_center

    # Platform plane: from core faces
    core_normal = fn[core_faces].mean(axis=0)
    core_normal = core_normal / (np.linalg.norm(core_normal) + 1e-12)
    core_center = centroids[core_faces].mean(axis=0)
    # Signed distance from plane
    rel = centroids - core_center
    plane_dist = np.abs(rel @ core_normal)

    # Candidate: has platform vertex AND near plane AND downward normal
    to_remove = candidate_mask & (plane_dist < z_margin) & (fn[:, 2] < normal_thresh)
    return to_remove


# ============================================================
#  Phase 4: Thin-Wall Cleanup
# ============================================================

def _thin_wall_cleanup(mesh, keep_mask, flatness_thresh=0.05, min_faces=100):
    """找极扁平连通分量并删除。"""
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


# ============================================================
#  主流程
# ============================================================

def remove_planar_artifacts(mesh,
                            normal_thresh=-0.9,
                            z_top_frac=0.10,
                            z_buffer=0.08,
                            z_margin=0.025,
                            flatness_thresh=0.05,
                            thin_wall_min_faces=100,
                            dry_run=False):
    """移除 mesh 中的大块平面伪影。

    Parameters
    ----------
    mesh : trimesh.Trimesh
    normal_thresh : 法向 z 分量阈值（默认 -0.9）
    z_top_frac : bbox_bottom 之上多少比例用于找平台核心
    z_buffer : 核心 z_max 之上允许生长的 buffer
    z_margin : platform plane 投影距离容差
    flatness_thresh : thin-wall 检测 flatness 阈值
    thin_wall_min_faces : thin-wall 检测最小面数
    dry_run : 只输出报告，不修改 mesh
    """
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return mesh, {"input_faces": 0, "removed": 0}

    mesh_area = float(mesh.area)
    bbox = mesh.bounds
    bbox_diag = float(np.linalg.norm(bbox[1] - bbox[0]))

    # Phase 1
    core_faces, all_components = _find_core_platform(
        mesh, normal_thresh=normal_thresh, z_top_frac=z_top_frac)
    if len(core_faces) == 0:
        report = dict(input_faces=n_faces, mesh_area=mesh_area, bbox_diag=bbox_diag,
                      removed=0, platform_found=False)
        return mesh, report

    # Phase 2
    candidate_mask, platform_verts = _vertex_bfs_growth(mesh, core_faces, z_buffer=z_buffer)

    # Phase 3
    to_remove = _filter_by_plane_distance(
        mesh, candidate_mask, core_faces, z_margin=z_margin, normal_thresh=normal_thresh)
    n_phase3 = int(to_remove.sum())

    # Phase 4
    keep_mask = ~to_remove
    keep_mask, n_phase4 = _thin_wall_cleanup(
        mesh, keep_mask, flatness_thresh=flatness_thresh, min_faces=thin_wall_min_faces)
    to_remove = ~keep_mask
    n_removed = int(to_remove.sum())

    # Count kept components
    if keep_mask.sum() > 0:
        adj = np.asarray(mesh.face_adjacency)
        keep_indices = np.where(keep_mask)[0]
        idx_map = np.full(n_faces, -1, dtype=int)
        idx_map[keep_indices] = np.arange(len(keep_indices))
        ka = adj[keep_mask[adj[:, 0]] & keep_mask[adj[:, 1]]]
        compact_ka = idx_map[ka]
        g = sparse.csr_matrix(
            (np.ones(len(compact_ka), dtype=np.float32), (compact_ka[:, 0], compact_ka[:, 1])),
            shape=(len(keep_indices), len(keep_indices)))
        _, labels = connected_components(g, directed=False)
        n_kept_components = int(np.bincount(labels, minlength=len(keep_indices)).max())
    else:
        n_kept_components = 0

    report = dict(
        input_faces=n_faces, mesh_area=mesh_area, bbox_diag=bbox_diag,
        bbox=bbox.tolist(), platform_found=True,
        platform_core_faces=len(core_faces),
        platform_verts=len(platform_verts),
        removed=n_removed, removed_ratio=n_removed / n_faces,
        kept_components=n_kept_components,
        phases=dict(
            phase1_core_faces=len(core_faces),
            phase2_candidates=int(candidate_mask.sum()),
            phase3_plane_filter=n_phase3,
            phase4_cleanup=n_phase4,
        ),
        thresholds=dict(
            normal_thresh=normal_thresh, z_top_frac=z_top_frac,
            z_buffer=z_buffer, z_margin=z_margin,
            flatness_thresh=flatness_thresh,
            thin_wall_min_faces=thin_wall_min_faces,
        ),
        components=all_components,
    )
    if dry_run or n_removed == 0:
        return mesh, report

    try:
        cleaned = _rebuild_mesh(mesh, ~to_remove)
    except Exception as e:
        print(f"ERROR: rebuild failed: {e}", file=sys.stderr)
        return mesh, report
    if cleaned is None or len(cleaned.faces) == 0:
        print("ERROR: cleaning resulted in empty mesh", file=sys.stderr)
        return mesh, report
    return cleaned, report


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


def print_report(report, title="Flat Platform Remover v3"):
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Input faces: {report['input_faces']}")
    print(f"Mesh area: {report['mesh_area']:.4f}")
    if report.get('bbox'):
        print(f"BBox: {np.array(report['bbox'])[0]} ... {np.array(report['bbox'])[1]}")
    print(f"Platform found: {report['platform_found']}")
    if report['platform_found']:
        print(f"  Core faces (Phase 1): {report['platform_core_faces']}")
        print(f"  Platform verts (Phase 2): {report['platform_verts']}")
        print(f"  Candidates (Phase 2): {report['phases']['phase2_candidates']}")
        print(f"  Removed by plane filter (Phase 3): {report['phases']['phase3_plane_filter']}")
        print(f"  Removed by cleanup (Phase 4): {report['phases']['phase4_cleanup']}")
    print(f"Kept components: {report.get('kept_components', 0)}")
    print(f"Total removed: {report['removed']} ({report['removed_ratio']:.4f})")
    print("Thresholds:")
    for k, v in report["thresholds"].items():
        print(f"  {k}: {v}")
    if report.get("components"):
        print("-" * 60)
        print(f"{'Flatness':>9} {'Aspect':>8} {'Faces':>7} {'Area':>10} {'Z_range':>20}")
        for c in sorted(report["components"], key=lambda x: x["flatness"])[:10]:
            z_str = f"[{c['z_min']:.3f}, {c['z_max']:.3f}]"
            print(f"{c['flatness']:>9.5f} {c['aspect']:>8.1f} "
                  f"{c['n_faces']:>7} {c['area']:>10.6f} {z_str:>20}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="移除生成式 GLB mesh 中的大块平面伪影 (v3 - vertex growth)")
    parser.add_argument("input", help="输入 mesh")
    parser.add_argument("output", help="输出 mesh")
    parser.add_argument("--normal-thresh", type=float, default=-0.9)
    parser.add_argument("--z-top-frac", type=float, default=0.10)
    parser.add_argument("--z-buffer", type=float, default=0.08)
    parser.add_argument("--z-margin", type=float, default=0.025)
    parser.add_argument("--flatness-thresh", type=float, default=0.05)
    parser.add_argument("--thin-wall-min-faces", type=int, default=100)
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
        z_buffer=args.z_buffer,
        z_margin=args.z_margin,
        flatness_thresh=args.flatness_thresh,
        thin_wall_min_faces=args.thin_wall_min_faces,
        dry_run=args.dry_run,
    )

    print_report(report, title=f"Report: {input_path.name}")

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w") as f:
            def make_serializable(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, np.floating):
                    return float(obj)
                if isinstance(obj, np.integer):
                    return int(obj)
                return obj
            json.dump(report, f, indent=2, default=make_serializable)
        print(f"Report saved: {args.report_json}")

    if args.dry_run:
        print("Dry run, no output written.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.export(str(output_path))
    print(f"Saved: {output_path} ({len(cleaned.faces)} faces)")


if __name__ == "__main__":
    main()
