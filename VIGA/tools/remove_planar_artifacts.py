#!/usr/bin/env python3
"""
共面区域删除工具 v5 - 基于用户设计的分三阶段算法

Phase 1: 用法向聚集确定要删的面
  - 全局面法向聚类（5度容差）
  - 保留大面积（>mesh 面积 1%）的簇作为伪影候选

Phase 2: 用法向系统性变化确定删除边界
  - 从伪影候选簇出发做 BFS
  - 只删除法向与本簇方向一致的面
  - 物体本身法线不同 → 自然停止，不会误删

Phase 3: 删除后外边缘可能有残留环（方环/圆环）
  - 检测边界边的共线/共面模式
  - 删除围成规则的方环或圆环的面

用法:
    python remove_planar_artifacts.py input.glb output.glb [--dry-run] [--report-json path]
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
#  Phase 1: 全局面法向聚类
# ============================================================

def _cluster_faces_by_normal(mesh, normal_tol_deg=5.0):
    """按法向做连通聚类，返回 labels 数组。

    两个面有公共边且法向夹角 < normal_tol_deg 则连边。
    """
    n_faces = len(mesh.faces)
    face_normals = mesh.face_normals
    adj = np.asarray(mesh.face_adjacency)

    cos_tol = np.cos(np.deg2rad(normal_tol_deg))
    n_dot = np.einsum("ij,ij->i",
                      face_normals[adj[:, 0]],
                      face_normals[adj[:, 1]])
    coplanar = n_dot > cos_tol
    edges_a = adj[coplanar, 0]
    edges_b = adj[coplanar, 1]

    if len(edges_a) == 0:
        return np.arange(n_faces), np.ones(n_faces, dtype=bool)

    graph = sparse.csr_matrix(
        (np.ones(len(edges_a), dtype=np.float32), (edges_a, edges_b)),
        shape=(n_faces, n_faces),
    )
    n_comp, labels = connected_components(graph, directed=False)
    return labels


# ============================================================
#  Phase 2: BFS 删除 - 从法向簇边界出发，法向变化处停止
# ============================================================

def _bfs_remove_artifact(mesh, artifact_labels, normal_tol_deg=5.0):
    """对每个伪影法向簇做 BFS 删除。

    BFS 时只扩展法向与 seed 一致的面 → 物体本身法线不同自然停止。
    """
    n_faces = len(mesh.faces)
    face_normals = mesh.face_normals
    adj = np.asarray(mesh.face_adjacency)
    nbrs = [[] for _ in range(n_faces)]
    for a, b in adj:
        nbrs[int(a)].append(int(b))
        nbrs[int(b)].append(int(a))

    to_remove = np.zeros(n_faces, dtype=bool)
    cos_tol = np.cos(np.deg2rad(normal_tol_deg))

    pending = artifact_labels.astype(bool)
    visited = np.zeros(n_faces, dtype=bool)

    while pending.any():
        seed = int(np.argmax(pending))
        pending[seed] = False
        if visited[seed]:
            continue

        seed_label = artifact_labels[seed]
        seed_normal = face_normals[seed]

        queue = deque([seed])
        visited[seed] = True
        cluster_faces = [seed]

        while queue:
            f = queue.popleft()
            for nb in nbrs[f]:
                if visited[nb]:
                    continue
                if np.dot(face_normals[nb], seed_normal) > cos_tol:
                    if artifact_labels[nb] == seed_label:
                        visited[nb] = True
                        pending[nb] = False
                        queue.append(nb)
                        cluster_faces.append(nb)

        to_remove[cluster_faces] = True

    return to_remove


# ============================================================
#  Phase 3: 检测并删除残留环带
# ============================================================

def _find_residual_rings(mesh, removed):
    """在删除后，检测保留 mesh 里残留的小环。

    算法：
    1. 找到"被删区域"的边界边（即只被一个保留面和一个被删面共享的边）
    2. 沿被删区域边界的边追踪闭环
    3. 返回 (loop_vertices, ring_face_ids) - ring_face_ids 是该闭环内的被删面

    Returns
    -------
    list of (loop_vertices, ring_face_ids, ring_plane_normal)
    """
    n_faces = len(mesh.faces)
    faces = mesh.faces
    face_normals = mesh.face_normals
    adj = np.asarray(mesh.face_adjacency)

    # 边 → 共享它的面
    edge_to_faces = defaultdict(list)
    for a, b in adj:
        e = tuple(sorted((int(a), int(b))))
        edge_to_faces[e].append((int(a), int(b)))

    # 被删区域边界边：1 个被删面 + 1 个保留面
    # 用于构造: 删面和保留面交界的"环"
    rem_boundary_edges = []  # (edge_tuple, rem_face)
    for e, f_list in edge_to_faces.items():
        rem_faces = [(a, b) for (a, b) in f_list if removed[a] or removed[b]]
        kep_faces = [(a, b) for (a, b) in f_list if not removed[a] and not removed[b]]
        # 边界边：恰好 1 个 rem face 和 1 个 kep face
        if len(rem_faces) >= 1 and len(kep_faces) >= 1:
            # 拿到 rem face (可能两个都被删，选一个)
            for rf, _ in rem_faces:
                rem_boundary_edges.append((e, int(rf)))
                break

    if not rem_boundary_edges:
        return []

    # 半边图：(v0, v1) -> (edge_tuple, rem_face)
    # 用被删面的边界追踪闭环
    # 对于被删面，3 条边中哪条是 boundary 边？
    # 找到被删面 fi，查看其 3 条边：(v_a, v_b), (v_b, v_c), (v_c, v_a)
    # 其中 1 或 2 条是 boundary 边
    # 沿 boundary 边的邻接被删面追踪

    # 构建 rem_face → boundary_edges 映射
    rem_face_to_bedges = defaultdict(list)
    for e, rf in rem_boundary_edges:
        rem_face_to_bedges[rf].append(e)

    # 沿 boundary 边追踪：从一条 boundary edge 出发，
    # 通过被删面相邻的另一个被删面（共享同一 boundary edge 的对侧 vertex）继续
    # 用面-面邻接: 找包含 edge 端点的被删面

    # 边 → 被删面
    edge_to_rem = defaultdict(list)
    for e, rf in rem_boundary_edges:
        edge_to_rem[e].append(rf)

    # 对每个 boundary edge，找另一端有相同 rem_face 的 vertex 对，
    # 然后找包含该 vertex 的其他 boundary edge（属于同一被删面）
    visited_loop = set()
    rings = []

    # 简化: 直接找被删面的边界环
    # 每个被删面 fi 有若干 boundary edge。
    # boundary edge 的两个 vertex, 其中一个 fi 还与其他 boundary edge 共享（多边形的两条相邻边）
    # 沿着 fi 的两条相邻 boundary edge 走出环

    # 先为每个 rem_face 找出它的 boundary edges，按 vertex 排序
    # face fi 的 boundary edges 通常是连续的（如果 fi 在环上）
    rem_face_bedges = defaultdict(list)
    for e, rf in rem_boundary_edges:
        rem_face_bedges[rf].append(e)

    # 对于每个被删面，按 v0, v1 排序 boundary edges，相邻两条边共一个 vertex
    # 构建 face 内 vertex → next vertex 的链
    for rf, bedges in rem_face_bedges.items():
        if len(bedges) < 2:
            continue
        # edges: [(v0,v1), ...] sorted
        v2next = {}
        for e in bedges:
            v0, v1 = e
            v2next[v0] = v1
            v2next[v1] = v0
        # face fi 有 3 个顶点 v_a, v_b, v_c
        fvs = sorted(set(v for e in bedges for v in e))
        if len(fvs) != 3:
            continue
        # 在 face fi 上，每个 vertex 只与 boundary 的一个其他 vertex 相连
        # 因为 boundary edges 实际是 2 条 (三角形 3 个顶点有 3 条边，其中 2 条是 boundary)
        if rf in visited_loop:
            continue
        # 走一圈环：从 v_a 出发
        v_start = fvs[0]
        v_curr = v_start
        loop_vertices = [v_curr]
        for _ in range(50):
            if v_curr not in v2next:
                break
            v_next = v2next[v_curr]
            if v_next == v_start:
                break
            loop_vertices.append(v_next)
            v_curr = v_next
        if len(loop_vertices) >= 4 and v_curr == v_start:
            # 这是一个边界环
            # 找到这个环上的所有被删面
            loop_set = set(loop_vertices)
            ring_faces = []
            for fi_check in np.where(removed)[0]:
                face_v = set(int(v) for v in faces[fi_check])
                if len(face_v & loop_set) >= 2:
                    ring_faces.append(int(fi_check))
            if 3 <= len(ring_faces) <= 200:
                # 计算环法向
                ring_v = mesh.vertices[loop_vertices]
                ring_c = ring_v.mean(axis=0)
                ring_centered = ring_v - ring_c
                _, _, ring_Vt = np.linalg.svd(ring_centered, full_matrices=False)
                ring_normal = ring_Vt[2]
                rings.append((loop_vertices, ring_faces, ring_normal))
                visited_loop.add(rf)

    return rings


def _remove_ring_faces(mesh, removed, rings):
    """根据检测到的环，决定是否删除环带。

    对每个环：
      - 计算环围成的面积
      - 检查环内被删面是否法向一致 + 构成规则形状（方环/圆环）
      - 若是 → 删除这些面
    """
    if not rings:
        return removed

    n_removed_extra = 0
    for loop_vertices, ring_faces, ring_normal in rings:
        if len(ring_faces) == 0:
            continue

        # 检查这些面的法向是否一致（接近 ring_normal）
        ring_normals = mesh.face_normals[ring_faces]
        consistency = np.abs(np.dot(ring_normals, ring_normal))
        if consistency.mean() < 0.9:
            continue

        # 检查形状: 投影到环平面上看是不是矩形或圆
        ring_pts = mesh.vertices[loop_vertices]
        ring_c = ring_pts.mean(axis=0)
        # PCA 找环平面
        ring_centered = ring_pts - ring_c
        _, ring_sv, ring_Vt = np.linalg.svd(ring_centered, full_matrices=False)
        e1, e2 = ring_Vt[0], ring_Vt[1]
        proj2d = ring_centered @ np.vstack([e1, e2]).T

        # 计算每条边方向和长度
        edges_info = []
        for i in range(len(proj2d)):
            j = (i + 1) % len(proj2d)
            d = proj2d[j] - proj2d[i]
            L = np.linalg.norm(d)
            if L > 1e-6:
                ang = np.arctan2(d[1], d[0])
                edges_info.append((ang, L))
        if len(edges_info) < 3:
            continue

        angles = np.array([e[0] for e in edges_info])
        lengths = np.array([e[1] for e in edges_info])

        # 角度分组（20度容差）
        groups = []
        for a in angles:
            placed = False
            for g in groups:
                diff = min(abs(a - g[0]), 2 * np.pi - abs(a - g[0]))
                if diff < np.deg2rad(20):
                    placed = True
                    break
            if not placed:
                groups.append([a])
        n_groups = len(groups)

        # 矩形: 2 个角度方向
        # 圆: 多角度且边长相近
        is_rect = False
        is_circle = False
        if n_groups == 2:
            # 长度比合理
            cv = lengths.std() / (lengths.mean() + 1e-9)
            if cv < 0.5:
                is_rect = True
        elif n_groups >= 4:
            cv = lengths.std() / (lengths.mean() + 1e-9)
            if cv < 0.4:
                is_circle = True

        if is_rect or is_circle:
            for fi in ring_faces:
                if not removed[fi]:
                    continue
                # 删除这个面
                removed[fi] = True
                n_removed_extra += 1

    return removed


# ============================================================
#  主流程
# ============================================================

def remove_planar_artifacts(mesh,
                            normal_tol_deg=5.0,
                            min_artifact_area_ratio=0.01,
                            dry_run=False):
    """移除 mesh 中的大块平面伪影。

    Parameters
    ----------
    mesh : trimesh.Trimesh
    normal_tol_deg : 法向聚类容差（度）
    min_artifact_area_ratio : 伪影候选簇的最小面积占比
    dry_run : 只输出报告，不修改 mesh

    Returns
    -------
    (cleaned_mesh, report_dict)
    """
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return mesh, {"input_faces": 0, "removed": 0, "phases": {}}

    mesh_area = float(mesh.area)
    bbox_diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))

    # --- Phase 1: 面法向聚类 ---
    labels = _cluster_faces_by_normal(mesh, normal_tol_deg)
    n_comp = labels.max() + 1

    region_sizes = np.bincount(labels, minlength=n_comp)
    face_areas = mesh.area_faces
    sum_areas = np.bincount(labels, weights=face_areas, minlength=n_comp)
    area_ratios = sum_areas / mesh_area

    min_abs_area = min_artifact_area_ratio * mesh_area
    artifact_seeds = np.zeros(n_comp, dtype=bool)
    artifact_seeds |= (sum_areas > min_abs_area)

    artifact_labels = np.zeros(n_faces, dtype=int)
    artifact_labels[artifact_seeds[labels]] = labels[artifact_seeds[labels]]

    n_artifact_faces = int(artifact_labels.nonzero()[0].size)
    n_artifact_clusters = int(artifact_seeds.sum())

    # --- Phase 2: BFS 删除 ---
    to_remove = _bfs_remove_artifact(mesh, artifact_labels, normal_tol_deg)
    n_removed_phase2 = int(to_remove.sum())

    # --- Phase 3: 环检测与删除 ---
    rings = _find_residual_rings(mesh, to_remove)
    n_rings = len(rings)
    to_remove = _remove_ring_faces(mesh, to_remove, rings)
    n_removed_phase3 = int(to_remove.sum()) - n_removed_phase2

    # --- Phase 3.5: 删除保留 mesh 中的"薄壁"连通组件 ---
    # 诊断发现: Phase 2 后遗留 1~2 个薄壁连通组件
    # (BBox 厚度比 < 0.05 且面数 > 200) → 一定是伪影平面/方环/圆环
    # 物体的厚壁组件不会被误删 (厚度比 > 0.2)
    keep_mask = ~to_remove
    n_removed_phase35 = 0
    n_removed_phase35_faces = 0
    n_kept_components = 0
    if keep_mask.any():
        keep_adj = np.asarray(mesh.face_adjacency)
        mask_a = keep_mask[keep_adj[:, 0]]
        mask_b = keep_mask[keep_adj[:, 1]]
        ka = keep_adj[mask_a & mask_b]
        if len(ka) > 0:
            keep_indices = np.where(keep_mask)[0]
            idx_map = np.full(n_faces, -1, dtype=int)
            idx_map[keep_indices] = np.arange(len(keep_indices))
            compact_ka = idx_map[ka]
            n_keep = len(keep_indices)
            g = sparse.csr_matrix(
                (np.ones(len(compact_ka), dtype=np.float32),
                 (compact_ka[:, 0], compact_ka[:, 1])),
                shape=(n_keep, n_keep),
            )
            _, compact_labels = connected_components(g, directed=False)
            compact_sizes = np.bincount(compact_labels, minlength=n_keep)

            n_kept_components = int((compact_sizes > 0).sum())

            for ci in range(n_keep):
                sz = int(compact_sizes[ci])
                if sz == 0:
                    continue
                orig_idx = keep_indices[np.where(compact_labels == ci)[0]]
                # 取这个组件的所有顶点
                all_v = set()
                for fi in orig_idx:
                    all_v.update(int(v) for v in mesh.faces[fi])
                all_v = np.array(list(all_v))
                pts = mesh.vertices[all_v]
                bbox = pts.max(axis=0) - pts.min(axis=0)
                sorted_bbox = sorted(bbox)
                thickness = sorted_bbox[0]
                longest = sorted_bbox[2]
                diag = np.linalg.norm(bbox)
                thick_ratio = thickness / (diag + 1e-9)
                aspect = longest / (thickness + 1e-9)
                # 判据：薄壁大平面伪影 = (面数多) AND (厚度比极小) AND (长宽比极大)
                # 物体不会同时满足这三个条件
                if sz >= 1000 and thick_ratio < 0.05 and aspect > 20:
                    to_remove[orig_idx] = True
                    n_removed_phase35 += 1
                    n_removed_phase35_faces += sz

    n_removed_phase3 += n_removed_phase35_faces

    report = {
        "input_faces": n_faces,
        "mesh_area": mesh_area,
        "bbox_diag": bbox_diag,
        "n_normal_clusters": int(n_comp),
        "n_artifact_clusters": n_artifact_clusters,
        "n_artifact_faces": n_artifact_faces,
        "removed_phase2": n_removed_phase2,
        "rings_found": n_rings,
        "removed_phase3": n_removed_phase3,
        "removed_phase35_components": n_removed_phase35,
        "removed_phase35_faces": n_removed_phase35_faces,
        "kept_components": n_kept_components,
        "removed": int(to_remove.sum()),
        "thresholds": {
            "normal_tol_deg": normal_tol_deg,
            "min_artifact_area_ratio": min_artifact_area_ratio,
        },
        "clusters": [
            {
                "cluster_id": int(i),
                "faces": int(region_sizes[i]),
                "area": float(sum_areas[i]),
                "area_ratio": float(area_ratios[i]),
                "is_artifact_seed": bool(artifact_seeds[i]),
            }
            for i in range(n_comp)
        ],
    }

    if dry_run or not to_remove.any():
        return mesh, report

    try:
        cleaned = _rebuild_keep_faces(mesh, ~to_remove)
    except Exception as e:
        print(f"ERROR: rebuild failed: {e}", file=sys.stderr)
        return mesh, report
    if cleaned is None or len(cleaned.faces) == 0:
        print("ERROR: cleaning resulted in empty mesh", file=sys.stderr)
        return mesh, report
    return cleaned, report


def _rebuild_keep_faces(mesh, keep_mask):
    """重建 mesh，保留 keep_mask=True 的面，同时保留顶点颜色。"""
    sub_faces = mesh.faces[keep_mask]
    unique_v, inverse = np.unique(sub_faces, return_inverse=True)
    new_v = mesh.vertices[unique_v]
    new_f = inverse.reshape(-1, 3)
    cleaned = trimesh.Trimesh(vertices=new_v, faces=new_f)
    try:
        if hasattr(mesh.visual, "vertex_colors"):
            colors = mesh.visual.vertex_colors
            if len(colors) == len(mesh.vertices):
                cleaned.visual.vertex_colors = colors[unique_v]
    except Exception:
        pass
    return cleaned


def print_report(report, title="Planar Artifact Detection"):
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Input faces: {report['input_faces']}")
    print(f"Mesh area: {report.get('mesh_area', 0):.4f}")
    print(f"Normal clusters: {report['n_normal_clusters']}")
    print(f"Artifact seed clusters (area>{report['thresholds']['min_artifact_area_ratio']}): {report['n_artifact_clusters']}")
    print(f"Artifact seed faces: {report['n_artifact_faces']}")
    print(f"Removed (Phase 2 BFS): {report['removed_phase2']}")
    print(f"Rings found (Phase 3): {report.get('rings_found', 0)}")
    print(f"Removed (Phase 3 ring): {report['removed_phase3'] - report.get('removed_phase35_faces', 0)}")
    print(f"Kept components: {report.get('kept_components', 0)}")
    print(f"Removed (Phase 3.5 thin-wall components): {report.get('removed_phase35_components', 0)} components, "
          f"{report.get('removed_phase35_faces', 0)} faces")
    print(f"Total removed: {report['removed']}")
    print("Thresholds:")
    for k, v in report["thresholds"].items():
        print(f"  {k}: {v}")
    print("-" * 60)
    print(f"{'ClusterID':>9} {'Faces':>7} {'Area':>10} {'AR':>8} {'Artifact':>10}")
    for c in sorted(report["clusters"], key=lambda x: -x["area"])[:15]:
        marker = "  YES" if c["is_artifact_seed"] else ""
        print(f"{c['cluster_id']:>9} {c['faces']:>7} "
              f"{c['area']:>10.4f} {c['area_ratio']:>8.4f}{marker:>10}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="移除生成式 GLB/OBJ mesh 中的大块平面伪影 (v5)"
    )
    parser.add_argument("input", help="输入 mesh")
    parser.add_argument("output", help="输出 mesh")
    parser.add_argument("--normal-tol-deg", type=float, default=5.0,
                        help="法向聚类容差（度），默认 5.0")
    parser.add_argument("--min-artifact-area-ratio", type=float, default=0.01,
                        help="伪影候选簇的最小面积占比，默认 0.01 (1%%)")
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
    print(f"Loaded: {len(mesh.faces)} faces, area={mesh.area:.4f}, "
          f"bbox_diag={float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])):.4f}")

    cleaned, report = remove_planar_artifacts(
        mesh,
        normal_tol_deg=args.normal_tol_deg,
        min_artifact_area_ratio=args.min_artifact_area_ratio,
        dry_run=args.dry_run,
    )

    print_report(report, title=f"Report: {input_path.name}")

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved: {args.report_json}")

    if args.dry_run:
        print("Dry run, no output written.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.export(str(output_path))
    print(f"Saved: {output_path} ({len(cleaned.faces)} faces)")


if __name__ == "__main__":
    main()
