#!/usr/bin/env python3
"""
Flat Platform Remover v2 - 基于极薄扁平结构的平台检测与删除算法

问题诊断 (03.glb):
  - 平台 Y 方向厚度仅 ~0.005，而物体 Y 跨度 ~0.45，比例 0.011
  - 平台 face normal 主要朝下 (nz < -0.9)
  - 平台位于 bbox bottom 附近 (z in [-0.999, -0.973])
  - 原算法问题: 法向容差大导致扩散误删物体；外边缘法线变化导致漏删

核心设计原则:
  1. 不依赖面积阈值（平台很小，只有 0.06%）
  2. 用极薄扁平性 (y_extent / max(x_extent, z_extent) << 1) 作为主要判据
  3. 用 bbox bottom 锚定，精确控制扩散范围
  4. 两阶段：先找到平台核心，再生长覆盖外边缘

Phase 1: 找到极薄扁平连通组件（平台核心）
  - horizontal downward faces (nz < -0.9) near bbox bottom
  - 对这些面做连通聚类
  - 对每个连通组件计算 vertex bbox 的 flatness = min_axis / max_axis
  - 选择 flatness 最小且面积 > 阈值的组件作为平台核心

Phase 2: Bottom-Anchored Growth
  - 从平台核心出发，用极小法向容差 (2°) 生长
  - 只允许生长到 centroid z < (bbox_bottom + max_core_z) 的面
  - 这样外边缘 (z 更高) 也能被覆盖，只要法线一致

Phase 3: Thin-Wall Cleanup
  - 对保留下来的 mesh 做连通分量分析
  - 计算每个分量的 vertex bbox flatness
  - 极扁平的 (flatness < 0.05) 且面数 > 阈值 → 删除

用法:
    python remove_planar_artifacts_v2.py input.glb output.glb [--dry-run] [--report-json path]
"""

import argparse
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components


# ============================================================
#  Phase 1: 找极薄扁平连通组件（平台核心检测）
# ============================================================

def _find_flat_components(mesh, normal_thresh=-0.9, z_top_frac=0.10):
    """找水平朝下且位于 bbox bottom 附近的极薄扁平连通组件。

    Returns
    -------
    (flat_component_face_indices, component_info_list)
        flat_component_face_indices: face indices of the flattest large component
        component_info_list: list of dicts with info about each component
    """
    n_faces = len(mesh.faces)
    fn = mesh.face_normals
    centroids = mesh.triangles_center
    areas = mesh.area_faces
    adj = np.asarray(mesh.face_adjacency)
    bbox = mesh.bounds

    bottom_z = bbox[0, 2]
    z_top = bottom_z + z_top_frac

    # 候选面: 法向朝下 & 靠近 bbox bottom
    candidates = (fn[:, 2] < normal_thresh) & (centroids[:, 2] < z_top)
    c_idx = np.where(candidates)[0]

    if len(c_idx) < 3:
        return np.array([], dtype=int), []

    # 连通聚类
    ca, cb = adj[:, 0], adj[:, 1]
    c_a_in = np.isin(ca, c_idx)
    c_b_in = np.isin(cb, c_idx)
    c_both = c_a_in & c_b_in

    if c_both.sum() < 1:
        return np.array([], dtype=int), []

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
            all_v.update(int(v) for v in mesh.faces[fi])
        all_v_arr = np.array(list(all_v))
        pts = mesh.vertices[all_v_arr]
        v_bbox = pts.max(axis=0) - pts.min(axis=0)
        sorted_bbox = sorted(v_bbox)
        flatness = sorted_bbox[0] / (sorted_bbox[2] + 1e-12)
        aspect = sorted_bbox[2] / (sorted_bbox[0] + 1e-12)

        info = dict(
            ci=ci, n_faces=len(cfaces), area=careas,
            v_bbox=v_bbox.tolist(), flatness=flatness, aspect=aspect,
            z_min=centroids[cfaces, 2].min(),
            z_max=centroids[cfaces, 2].max(),
            face_indices=cfaces.tolist(),
        )
        component_info.append(info)

    if not component_info:
        return np.array([], dtype=int), []

    # 选 flatness 最小且面积足够大的组件
    # 要求: flatness 极小 (平台) + 面数 >= 10
    valid = [c for c in component_info if c["n_faces"] >= 10]
    if not valid:
        return np.array([], dtype=int), component_info

    best = min(valid, key=lambda c: c["flatness"])
    return np.array(best["face_indices"], dtype=int), component_info


# ============================================================
#  Phase 2: Bottom-Anchored BFS Growth
# ============================================================

def _bottom_anchored_growth(mesh, seed_faces, normal_tol_deg=2.0):
    """从种子面出发，用极小法向容差生长，覆盖平台外边缘。

    生长边界由 z_max 控制（种子面的最高 z），而非法向变化。
    这确保外边缘也能被覆盖，只要它法向一致。

    Returns
    -------
    np.ndarray of face indices to remove (connected to seeds, matching criteria)
    """
    n_faces = len(mesh.faces)
    fn = mesh.face_normals
    centroids = mesh.triangles_center
    adj = np.asarray(mesh.face_adjacency)

    cos_tol = np.cos(np.deg2rad(normal_tol_deg))

    # 找种子的代表法向（朝下的水平面法向）
    seed_normals = fn[seed_faces]
    seed_normal = seed_normals.mean(axis=0)
    seed_normal = seed_normal / (np.linalg.norm(seed_normal) + 1e-12)

    # z 生长上限：种子的最高 z + 一个小缓冲
    z_max_seed = centroids[seed_faces, 2].max()

    # 构建邻接表
    nbrs = [[] for _ in range(n_faces)]
    for a, b in adj:
        nbrs[int(a)].append(int(b))
        nbrs[int(b)].append(int(a))

    # BFS
    to_remove = np.zeros(n_faces, dtype=bool)
    to_remove[seed_faces] = True
    queue = deque(list(seed_faces))

    while queue:
        f = queue.popleft()
        f_normal = fn[f]
        # 只接受法向与种子法向足够接近的面
        if np.dot(f_normal, seed_normal) < cos_tol:
            continue
        # 只接受 z 不超过上限的面
        if centroids[f, 2] > z_max_seed + 0.05:
            continue

        for nb in nbrs[f]:
            if to_remove[nb]:
                continue
            # 检查法向相似度
            if np.dot(fn[nb], seed_normal) >= cos_tol:
                # 检查 z 限制
                if centroids[nb, 2] <= z_max_seed + 0.05:
                    to_remove[nb] = True
                    queue.append(nb)

    return to_remove


# ============================================================
#  Phase 3: Thin-Wall Cleanup（清理残留平台碎块）
# ============================================================

def _thin_wall_cleanup(mesh, keep_mask, flatness_thresh=0.05, min_faces=100):
    """在保留 mesh 中找极扁平连通分量并删除。

    物体主体不会满足 flatness << 1 的条件，所以不会误删。
    """
    n_faces = len(mesh.faces)
    adj = np.asarray(mesh.face_adjacency)

    keep_indices = np.where(keep_mask)[0]
    if len(keep_indices) < 2:
        return keep_mask, 0

    idx_map = np.full(n_faces, -1, dtype=int)
    idx_map[keep_indices] = np.arange(len(keep_indices))

    ka = adj[keep_mask[adj[:, 0]] & keep_mask[adj[:, 1]]]
    compact_ka = idx_map[ka]
    n_keep = len(keep_indices)

    g = sparse.csr_matrix(
        (np.ones(len(compact_ka), dtype=np.float32),
         (compact_ka[:, 0], compact_ka[:, 1])),
        shape=(n_keep, n_keep))
    _, compact_labels = connected_components(g, directed=False)
    compact_sizes = np.bincount(compact_labels, minlength=n_keep)

    to_remove_local = np.zeros(n_keep, dtype=bool)
    n_removed = 0

    for ci in range(n_keep):
        sz = int(compact_sizes[ci])
        if sz < min_faces:
            continue

        orig_idx = keep_indices[np.where(compact_labels == ci)[0]]
        all_v = set()
        for fi in orig_idx:
            all_v.update(int(v) for v in mesh.faces[fi])
        pts = mesh.vertices[np.array(list(all_v))]
        v_bbox = pts.max(axis=0) - pts.min(axis=0)
        sorted_bbox = sorted(v_bbox)
        flatness = sorted_bbox[0] / (sorted_bbox[2] + 1e-12)
        aspect = sorted_bbox[2] / (sorted_bbox[0] + 1e-12)

        # 极扁平的分量一定是平台/薄壁
        if flatness < flatness_thresh and aspect > 15:
            to_remove_local[ci] = True
            n_removed += sz

    # 构建最终 keep_mask
    removed_from_keep = np.zeros(n_keep, dtype=bool)
    for ci in range(n_keep):
        if to_remove_local[ci]:
            orig_idx = keep_indices[np.where(compact_labels == ci)[0]]
            removed_from_keep[np.where(compact_labels == ci)[0]] = True

    final_keep_mask = keep_mask.copy()
    final_keep_mask[keep_indices[removed_from_keep]] = False

    return final_keep_mask, n_removed


# ============================================================
#  主流程
# ============================================================

def remove_planar_artifacts(mesh,
                            normal_thresh=-0.9,
                            z_top_frac=0.10,
                            normal_tol_deg=2.0,
                            flatness_thresh=0.05,
                            thin_wall_min_faces=100,
                            dry_run=False):
    """移除 mesh 中的大块平面伪影。

    Parameters
    ----------
    mesh : trimesh.Trimesh
    normal_thresh : 法向 z 分量阈值（默认 -0.9，即朝下 > 10° 的面）
    z_top_frac : bbox_bottom 之上多少比例用于找平台核心
    normal_tol_deg : BFS 生长法向容差（度）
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

    # --- Phase 1: 找极薄扁平连通组件 ---
    flat_faces, all_components = _find_flat_components(
        mesh, normal_thresh=normal_thresh, z_top_frac=z_top_frac)

    if len(flat_faces) == 0:
        report = {
            "input_faces": n_faces, "mesh_area": mesh_area,
            "bbox_diag": bbox_diag, "removed": 0,
            "platform_found": False,
            "phases": {"phase1_flat_faces": 0, "phase2_growth": 0, "phase3_cleanup": 0},
            "components": all_components,
        }
        return mesh, report

    # --- Phase 2: Bottom-Anchored Growth ---
    to_remove = _bottom_anchored_growth(mesh, flat_faces, normal_tol_deg=normal_tol_deg)
    n_phase2 = int(to_remove.sum())

    # --- Phase 3: Thin-Wall Cleanup ---
    keep_mask = ~to_remove
    keep_mask, n_phase3 = _thin_wall_cleanup(
        mesh, keep_mask,
        flatness_thresh=flatness_thresh,
        min_faces=thin_wall_min_faces)

    # 更新 to_remove
    to_remove = ~keep_mask
    n_removed = int(to_remove.sum())

    # 统计连通分量
    if keep_mask.sum() > 0:
        adj = np.asarray(mesh.face_adjacency)
        keep_indices = np.where(keep_mask)[0]
        idx_map = np.full(n_faces, -1, dtype=int)
        idx_map[keep_indices] = np.arange(len(keep_indices))
        ka = adj[keep_mask[adj[:, 0]] & keep_mask[adj[:, 1]]]
        compact_ka = idx_map[ka]
        g = sparse.csr_matrix(
            (np.ones(len(compact_ka), dtype=np.float32),
             (compact_ka[:, 0], compact_ka[:, 1])),
            shape=(len(keep_indices), len(keep_indices)))
        _, compact_labels = connected_components(g, directed=False)
        n_kept_components = int(np.bincount(compact_labels, minlength=len(keep_indices)).max())
    else:
        n_kept_components = 0

    report = {
        "input_faces": n_faces,
        "mesh_area": mesh_area,
        "bbox_diag": bbox_diag,
        "bbox": bbox.tolist(),
        "platform_found": True,
        "platform_core_faces": len(flat_faces),
        "removed": n_removed,
        "removed_ratio": n_removed / n_faces,
        "kept_components": n_kept_components,
        "phases": {
            "phase1_flat_faces": len(flat_faces),
            "phase2_growth": n_phase2,
            "phase3_cleanup": n_phase3,
        },
        "thresholds": {
            "normal_thresh": normal_thresh,
            "z_top_frac": z_top_frac,
            "normal_tol_deg": normal_tol_deg,
            "flatness_thresh": flatness_thresh,
            "thin_wall_min_faces": thin_wall_min_faces,
        },
        "components": all_components,
    }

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

    return cleaned, report


def _rebuild_mesh(mesh, keep_mask):
    """重建 mesh，保留 keep_mask=True 的面。"""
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


def print_report(report, title="Flat Platform Remover v2"):
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Input faces: {report['input_faces']}")
    print(f"Mesh area: {report['mesh_area']:.4f}")
    print(f"BBox: {np.array(report['bbox'])[0]} ... {np.array(report['bbox'])[1]}")
    print(f"Platform found: {report['platform_found']}")
    if report['platform_found']:
        print(f"Platform core faces (Phase 1): {report['platform_core_faces']}")
        print(f"Removed after growth (Phase 2): {report['phases']['phase2_growth']}")
        print(f"Removed by cleanup (Phase 3): {report['phases']['phase3_cleanup']}")
    print(f"Kept components: {report.get('kept_components', 0)}")
    print(f"Total removed: {report['removed']} ({report['removed_ratio']:.4f})")
    print("Thresholds:")
    for k, v in report["thresholds"].items():
        print(f"  {k}: {v}")
    if report.get("components"):
        print("-" * 60)
        print(f"{'Flatness':>9} {'Aspect':>8} {'Faces':>7} {'Area':>10} {'Z_range':>20}")
        for c in sorted(report["components"], key=lambda x: x["flatness"])[:15]:
            z_str = f"[{c['z_min']:.3f}, {c['z_max']:.3f}]"
            print(f"{c['flatness']:>9.5f} {c['aspect']:>8.1f} "
                  f"{c['n_faces']:>7} {c['area']:>10.6f} {z_str:>20}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="移除生成式 GLB/OBJ mesh 中的大块平面伪影 (v2 - flatness-based)")
    parser.add_argument("input", help="输入 mesh")
    parser.add_argument("output", help="输出 mesh")
    parser.add_argument("--normal-thresh", type=float, default=-0.9,
                        help="法向 z 分量阈值（默认 -0.9）")
    parser.add_argument("--z-top-frac", type=float, default=0.10,
                        help="bbox_bottom 之上多少比例用于找平台（默认 0.10）")
    parser.add_argument("--normal-tol-deg", type=float, default=2.0,
                        help="BFS 法向容差（度），默认 2.0")
    parser.add_argument("--flatness-thresh", type=float, default=0.05,
                        help="thin-wall flatness 阈值，默认 0.05")
    parser.add_argument("--thin-wall-min-faces", type=int, default=100,
                        help="thin-wall 检测最小面数，默认 100")
    parser.add_argument("--dry-run", action="store_true",
                        help="只输出报告，不写入文件")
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
        normal_tol_deg=args.normal_tol_deg,
        flatness_thresh=args.flatness_thresh,
        thin_wall_min_faces=args.thin_wall_min_faces,
        dry_run=args.dry_run,
    )

    print_report(report, title=f"Report: {input_path.name}")

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w") as f:
            json.dump(report, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else list(x) if isinstance(x, np.ndarray) else x)
        print(f"Report saved: {args.report_json}")

    if args.dry_run:
        print("Dry run, no output written.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.export(str(output_path))
    print(f"Saved: {output_path} ({len(cleaned.faces)} faces)")


if __name__ == "__main__":
    main()
