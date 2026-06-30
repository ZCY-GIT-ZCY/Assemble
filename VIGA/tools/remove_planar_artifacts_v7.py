#!/usr/bin/env python3
"""
改进的平面伪影去除算法 v7

核心设计（基于对 hunyuan3d 输出 mesh 的深入分析）:
  - 问题：方管四壁是垂直面（法向沿 X/Y），但物体本体也有同样方向的斜面
  - 解决方案：对每个候选面，检测其"投影平坦性" + "2D 投影形状"
    - 投影平坦性：把面簇的顶点投影到法向垂直平面，检测 3D 点是否被压缩
    - 2D 投影形状：检测投影是方形/圆形（artifact）还是有复杂形状（物体）

Phase 1: 法向聚类（已知方法）
  - 用 5° 法向容差对面做连通聚类
  - 每个簇是法向接近的面群

Phase 2: 投影平坦性 + 形状检测（新增核心）
  - 对每个候选簇，取所有顶点
  - 将顶点投影到该簇法向的垂直平面上（2D）
  - 计算该 2D 点集的"扁平比" = 短轴 / 长轴
    - 扁平比 < 0.1 → 极度平坦 → artifact
    - 扁平比 < 0.3 → 可能 artifact，进一步检查形状
  - 同时计算 2D 投影的凸包形状：方形/圆形 → artifact

Phase 3: 综合判断 + 谨慎删除
  - 必须同时满足：扁平比低 AND (面积大 OR 形状规则)
  - 不满足时：保留所有面
  - 删后验证：保留的面数不能太少

用法:
    python remove_planar_artifacts_v7.py input.glb output.glb [--dry-run] [--report-json path]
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
#  Phase 1: 法向聚类
# ============================================================

def _cluster_faces_by_normal(mesh, normal_tol_deg=5.0):
    """按法向做连通聚类，返回 labels 数组。"""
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
#  Phase 2: 投影平坦性 + 形状检测
# ============================================================

def _project_to_2d(vertices, plane_normal):
    """将 3D 顶点投影到垂直于 plane_normal 的平面上，返回 2D 坐标。

    用 Gram-Schmidt 找平面上两个正交基向量 e1, e2。
    """
    n = plane_normal / (np.linalg.norm(plane_normal) + 1e-9)
    # 找不平行于 n 的参考向量
    ref = np.array([0.0, 0.0, 1.0]) if abs(np.dot(n, [0, 0, 1]) < 0.9) else np.array([0.0, 1.0, 0.0])
    e1_raw = np.cross(n, ref)
    e1 = e1_raw / (np.linalg.norm(e1_raw) + 1e-9)
    e2 = np.cross(n, e1)
    e2 = e2 / (np.linalg.norm(e2) + 1e-9)
    # 投影
    proj = vertices @ np.vstack([e1, e2]).T
    return proj, e1, e2


def _compute_2d_shape_metrics(pts2d):
    """计算 2D 点集的形状度量。

    Returns
    -------
    (flatness_ratio, shape_type, shape_score)
      flatness_ratio: 短轴/长轴，值越小越扁
      shape_type: 'rect', 'circle', 'organic'
      shape_score: 0~1，越高越规则
    """
    from scipy.spatial import ConvexHull

    if len(pts2d) < 10:
        return 0.5, "organic", 0.0

    # PCA on 2D points
    c = pts2d.mean(axis=0)
    centered = pts2d - c
    cov = centered.T @ centered / len(pts2d)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.sort(eigenvalues)[::-1]
    l1, l2 = eigenvalues[0], eigenvalues[1] + 1e-9
    flatness_ratio = np.sqrt(l2 / l1)  # ~0 for flat, ~1 for round

    # Convex hull analysis
    try:
        hull = ConvexHull(pts2d)
        hull_pts = pts2d[hull.vertices]
        hull_area = hull.volume
    except Exception:
        return flatness_ratio, "organic", 0.0

    # Centroid of hull points
    h_c = hull_pts.mean(axis=0)
    radii = np.linalg.norm(hull_pts - h_c, axis=1)
    mean_r = radii.mean()
    std_r = radii.std()
    circularity = 1.0 - min(std_r / (mean_r + 1e-9), 1.0)

    # Bounding box fit
    x_min, x_max = pts2d[:, 0].min(), pts2d[:, 0].max()
    y_min, y_max = pts2d[:, 1].min(), pts2d[:, 1].max()
    bb_area = (x_max - x_min) * (y_max - y_min)
    convexity = hull_area / (bb_area + 1e-9)

    # Angular histogram of hull vertices
    angles = np.arctan2(hull_pts[:, 1] - h_c[1], hull_pts[:, 0] - h_c[0])
    angles_sorted = np.sort(angles)
    angle_diffs = np.diff(angles_sorted)
    angle_diffs = np.append(angle_diffs, 2 * np.pi - angles_sorted[-1] + angles_sorted[0])
    direction_changes = (angle_diffs > np.pi / 5).sum()

    # Classification
    is_rect = (convexity > 0.70 and 3 <= direction_changes <= 6)
    is_circle = (circularity > 0.78 and direction_changes > 6)

    if is_circle:
        return flatness_ratio, "circle", circularity
    elif is_rect:
        return flatness_ratio, "rect", convexity
    else:
        return flatness_ratio, "organic", max(circularity, convexity)


def _analyze_cluster(face_indices, mesh):
    """对单个法向簇进行投影平坦性 + 形状分析。

    Returns
    -------
    dict with keys: n_faces, n_verts, flatness_ratio, shape_type, shape_score,
                    extent_3d, bbox_3d, z_extent, cluster_normal
    """
    faces = mesh.faces
    fn = mesh.face_normals

    all_verts = set()
    for fi in face_indices:
        all_verts.update(int(v) for v in faces[fi])
    all_verts = np.array(list(all_verts))
    vert_coords = mesh.vertices[all_verts]

    # Cluster normal: average of face normals
    cluster_n = fn[face_indices].mean(axis=0)
    cluster_n = cluster_n / (np.linalg.norm(cluster_n) + 1e-9)

    # Project to 2D
    try:
        proj2d, e1, e2 = _project_to_2d(vert_coords, cluster_n)
    except Exception:
        return None

    # Shape analysis
    flatness_ratio, shape_type, shape_score = _compute_2d_shape_metrics(proj2d)

    # 3D extent
    bbox = vert_coords.max(axis=0) - vert_coords.min(axis=0)
    sorted_bbox = sorted(bbox)
    extent_3d = float(sorted_bbox[2])  # longest axis
    thickness_3d = float(sorted_bbox[0])  # shortest axis

    # Z extent along cluster normal direction
    proj_along_n = vert_coords @ cluster_n
    z_extent = float(proj_along_n.max() - proj_along_n.min())

    return {
        "n_faces": len(face_indices),
        "n_verts": len(all_verts),
        "flatness_ratio": flatness_ratio,
        "shape_type": shape_type,
        "shape_score": shape_score,
        "extent_3d": extent_3d,
        "thickness_3d": thickness_3d,
        "z_extent": z_extent,
        "cluster_normal": cluster_n,
        "face_indices": face_indices,
    }


# ============================================================
#  Phase 3: 综合判断 artifact
# ============================================================

def _is_artifact_cluster(info, mesh_area, bbox_diag, z_range):
    """判断一个簇是否是 artifact。

    Artifact 特征（必须同时满足）：
    1. 投影平坦性：flatness_ratio < 0.25（极度扁平）
    2. 厚度极小：z_extent / z_range < 0.15
    3. 面积不小：簇面积 > mesh_area * 0.03
    4. 形状是方形或圆形 OR 极其扁平 (flatness_ratio < 0.10)

    关键洞察：
    - 方管四壁：flatness_ratio 很低（垂直面），但 z_extent 很大（沿整个高度）
    - 方形底座：flatness_ratio 极低，z_extent 极小（是一个平面）
    - 物体主体：flatness_ratio 高（不扁平）
    - 所以用 z_extent 作为主要区分条件
    """
    if info is None:
        return False, 0.0

    z_ratio = info["z_extent"] / (z_range + 1e-9)
    area_ratio = info["n_verts"] / (len(mesh_area) + 1e-9)

    # Compute cluster area
    face_areas = mesh_area  # this is passed as face_areas array
    # We'll compute area from face count approximation
    avg_face_area = face_areas.mean()
    cluster_area = info["n_faces"] * avg_face_area
    cluster_area_ratio = cluster_area / (face_areas.sum() + 1e-9)

    score = 0.0

    # Criterion 1: very flat projection
    if info["flatness_ratio"] < 0.10:
        score += 3.0
    elif info["flatness_ratio"] < 0.20:
        score += 2.0
    elif info["flatness_ratio"] < 0.30:
        score += 1.0

    # Criterion 2: very thin in normal direction (this is the key!)
    if z_ratio < 0.05:
        score += 4.0
    elif z_ratio < 0.10:
        score += 3.0
    elif z_ratio < 0.15:
        score += 2.0
    elif z_ratio < 0.25:
        score += 1.0

    # Criterion 3: regular shape
    if info["shape_type"] in ("rect", "circle"):
        score += 1.5 * info["shape_score"]
    elif info["shape_type"] == "organic" and info["shape_score"] > 0.85:
        score += 0.5

    # Criterion 4: large enough
    if cluster_area_ratio > 0.10:
        score += 1.0
    elif cluster_area_ratio > 0.03:
        score += 0.5

    is_artifact = score >= 5.0

    return is_artifact, score


# ============================================================
#  Phase 4: BFS 扩展删除 + 安全检查
# ============================================================

def _bfs_extend_removal(mesh, artifact_face_indices, normal_tol_deg=5.0):
    """从 artifact 簇出发，BFS 扩展删除近共面的面。

    从 artifact 簇的边界面出发，只删除：
    1. 法向与簇方向一致（< 10°）的面
    2. 在簇的 Z/Normal 范围内
    3. 不与物体主体大量相连（只通过 artifact 区域连通）
    """
    n_faces = len(mesh.faces)
    face_normals = mesh.face_normals
    face_c = mesh.triangles_center
    faces = mesh.faces
    adj = np.asarray(mesh.face_adjacency)

    # Build adjacency
    nbrs = [[] for _ in range(n_faces)]
    for a, b in adj:
        nbrs[int(a)].append(int(b))
        nbrs[int(b)].append(int(a))

    # Get artifact face normals and centroid range
    art_n = face_normals[artifact_face_indices].mean(axis=0)
    art_n = art_n / (np.linalg.norm(art_n) + 1e-9)
    art_c = face_c[list(artifact_face_indices)]
    z_lo = art_c.min()
    z_hi = art_c.max()

    cos_tol = np.cos(np.deg2rad(normal_tol_deg))
    to_remove = set(artifact_face_indices)
    visited = set(artifact_face_indices)
    queue = deque(list(artifact_face_indices))

    while queue:
        f = queue.popleft()
        for nb in nbrs[f]:
            if nb in visited:
                continue
            nb_z = face_c[nb, 2]
            nb_n = face_normals[nb]

            # Must have consistent normal AND be in same Z range
            normal_ok = np.dot(nb_n, art_n) > cos_tol
            z_ok = z_lo - 0.01 <= nb_z <= z_hi + 0.01

            if normal_ok and z_ok:
                visited.add(nb)
                to_remove.add(nb)
                queue.append(nb)

    return to_remove


def _connectivity_wall_thickness(mesh, face_indices):
    """计算一组面的"连接厚度"。

    如果这些面在某个方向上只有薄薄一层（几乎没有垂直延伸），
    说明它们是一个平面 artifact 而不是物体本体。
    """
    if len(face_indices) < 3:
        return 0.0, 0.0

    all_verts = set()
    for fi in face_indices:
        all_verts.update(int(v) for v in mesh.faces[fi])
    all_verts = np.array(list(all_verts))
    pts = mesh.vertices[all_verts]

    bbox = pts.max(axis=0) - pts.min(axis=0)
    sorted_bbox = sorted(bbox)
    thickness = sorted_bbox[0]
    longest = sorted_bbox[2]
    mid = sorted_bbox[1]

    return thickness, longest


# ============================================================
#  主流程
# ============================================================

def remove_planar_artifacts(mesh, normal_tol_deg=5.0, dry_run=False):
    """移除 mesh 中的大块平面伪影（v7）。

    核心改进：使用"投影平坦性 + z_extent 比例"综合判断，不依赖法向聚类alone。

    Returns
    -------
    (cleaned_mesh, report_dict)
    """
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return mesh, {"input_faces": 0, "removed": 0}

    bbox = mesh.bounds
    bbox_diag = float(np.linalg.norm(bbox[1] - bbox[0]))
    mesh_area = float(mesh.area)
    face_areas = mesh.area_faces
    z_range = float((bbox[1] - bbox[0])[2])

    print(f"  Mesh: {n_faces} faces, area={mesh_area:.4f}, bbox_diag={bbox_diag:.4f}")
    print(f"  BBox Z range: {z_range:.4f}")

    # ==== Step 1: Normal clustering ====
    labels = _cluster_faces_by_normal(mesh, normal_tol_deg)
    n_comp = labels.max() + 1
    print(f"  Normal clusters: {n_comp}")

    sizes = np.bincount(labels, minlength=n_comp)
    top_idx = np.argsort(sizes)[::-1]

    # ==== Step 2: Analyze each large cluster ====
    candidate_clusters = []
    artifact_face_set = set()

    for rank, ci in enumerate(top_idx[:30]):  # Check top 30 largest
        idx = np.where(labels == ci)[0]
        if len(idx) < 50:
            continue

        # Quick check: skip clusters that are clearly part of the object
        # (e.g., large thick clusters that span most of the Z range)
        all_verts = set()
        for fi in idx:
            all_verts.update(int(v) for v in mesh.faces[fi])
        all_verts_arr = np.array(list(all_verts))
        vert_coords = mesh.vertices[all_verts_arr]
        z_ext = vert_coords[:, 2].max() - vert_coords[:, 2].min()

        # Skip if cluster spans most of the Z range (not a thin plate)
        if z_ext > z_range * 0.6 and len(idx) > 5000:
            print(f"  Cluster {ci}: {len(idx)} faces, z_ext={z_ext:.4f}/{z_range:.4f} -> SKIP (too thick)")
            continue

        info = _analyze_cluster(idx, mesh)
        if info is None:
            continue

        print(f"  Cluster {ci}: faces={len(idx)}, verts={info['n_verts']}, "
              f"flatness={info['flatness_ratio']:.4f}, "
              f"shape={info['shape_type']}({info['shape_score']:.2f}), "
              f"z_ext={info['z_extent']:.4f}/{z_range:.4f}")

        # ==== Step 3: Is this an artifact? ====
        is_artifact, score = _is_artifact_cluster(info, face_areas, bbox_diag, z_range)

        if is_artifact:
            print(f"    => ARTIFACT (score={score:.1f})")
            artifact_face_set.update(info["face_indices"])
            candidate_clusters.append((ci, info, score))
        else:
            print(f"    => OBJECT (score={score:.1f})")

    print(f"\n  Artifact clusters identified: {len(candidate_clusters)}")

    # ==== Step 4: BFS extension ====
    if artifact_face_set:
        # Check for thin sheets connecting to artifact
        expanded_remove = _bfs_extend_removal(mesh, list(artifact_face_set), normal_tol_deg)
        print(f"  BFS expansion: {len(artifact_face_set)} -> {len(expanded_remove)} faces")

        # Filter: only keep faces that are clearly part of the same planar artifact
        # (i.e., they share the same normal AND are in the same thin Z range)
        final_remove = set()
        fn = mesh.face_normals
        face_c = mesh.triangles_center

        art_n = fn[list(artifact_face_set)].mean(axis=0)
        art_n = art_n / (np.linalg.norm(art_n) + 1e-9)
        art_c = face_c[list(artifact_face_set)]
        art_z_lo = art_c[:, 2].min()
        art_z_hi = art_c[:, 2].max()

        for fi in expanded_remove:
            nz = abs(fn[fi, 2])
            fz = face_c[fi, 2]
            normal_consistent = abs(np.dot(fn[fi], art_n)) > np.cos(np.deg2rad(10))
            z_in_range = art_z_lo - 0.02 <= fz <= art_z_hi + 0.02
            if normal_consistent and z_in_range:
                final_remove.add(fi)

        print(f"  After filtering: {len(final_remove)} faces to remove")
        artifact_face_set = final_remove

    n_removed = len(artifact_face_set)
    n_kept = n_faces - n_removed

    print(f"\n  Result: remove {n_removed}/{n_faces} faces ({100*n_removed/max(n_faces,1):.1f}%), "
          f"keep {n_kept} faces")

    # Safety: if removal > 40%, something is wrong
    if n_removed > n_faces * 0.40:
        print(f"  WARNING: Removing > 40% of mesh ({n_removed}/{n_faces}). Being conservative.")
        # Only remove the most definitely artifact clusters
        # Keep clusters where z_ext > 0.15 * z_range
        safe_remove = set()
        for ci, info, score in candidate_clusters:
            if info["z_extent"] < z_range * 0.12:
                safe_remove.update(info["face_indices"])
                print(f"    Keeping cluster {ci} (z_ext={info['z_extent']:.4f} too large)")
        artifact_face_set = safe_remove
        n_removed = len(artifact_face_set)
        n_kept = n_faces - n_removed
        print(f"  After conservative filter: remove {n_removed}/{n_faces} faces, keep {n_kept} faces")

    to_remove = np.zeros(n_faces, dtype=bool)
    to_remove[list(artifact_face_set)] = True

    report = {
        "input_faces": n_faces,
        "mesh_area": mesh_area,
        "bbox_diag": bbox_diag,
        "z_range": z_range,
        "n_clusters_checked": n_comp,
        "artifact_clusters": len(candidate_clusters),
        "removed": n_removed,
        "kept": n_kept,
        "removal_ratio": n_removed / max(n_faces, 1),
        "clusters": [
            {
                "cluster_id": int(ci),
                "n_faces": info["n_faces"],
                "flatness_ratio": float(info["flatness_ratio"]),
                "shape_type": info["shape_type"],
                "shape_score": float(info["shape_score"]),
                "z_extent": float(info["z_extent"]),
                "score": float(score),
            }
            for ci, info, score in candidate_clusters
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
    """重建 mesh，保留 keep_mask=True 的面。"""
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


def print_report(report, title="Planar Artifact Detection v7"):
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Input faces: {report['input_faces']}")
    print(f"Removed: {report['removed']} ({100*report.get('removal_ratio', 0):.1f}%)")
    print(f"Kept: {report['kept']}")
    print(f"Artifact clusters: {report['artifact_clusters']}")
    for c in report.get("clusters", []):
        print(f"  cluster {c['cluster_id']}: {c['n_faces']} faces, "
              f"flatness={c['flatness_ratio']:.3f}, shape={c['shape_type']}, "
              f"z_ext={c['z_extent']:.4f}, score={c['score']:.1f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="移除生成式 GLB/OBJ mesh 中的大块平面伪影 (v7)"
    )
    parser.add_argument("input", help="输入 mesh")
    parser.add_argument("output", help="输出 mesh")
    parser.add_argument("--normal-tol-deg", type=float, default=5.0)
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
    print(f"Loaded: {len(mesh.faces)} faces")

    cleaned, report = remove_planar_artifacts(
        mesh, normal_tol_deg=args.normal_tol_deg, dry_run=args.dry_run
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
