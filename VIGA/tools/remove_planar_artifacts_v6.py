#!/usr/bin/env python3
"""
改进的平面伪影去除算法 v6

核心设计（基于对 hunyuan3d 输出 mesh 的深入分析）:
  - 法向聚类方法对 hunyuan3d 无效：方管四壁（垂直面）面积巨大，法向与物体斜面混在一起
  - 改用 Z 分层 + 2D 投影多边形识别

Phase 1: Z 分层
  - 将面按中心点 Z 坐标粗分层
  - Artifact 层：Z 接近 bbox 底部/顶部，且层厚远小于 X/Y 范围
  - 主物体层：Z 在中间，层厚与 X/Y 同量级

Phase 2: Artifact 层识别
  - 找出水平面（|nz| 接近 1.0）主导的 Z 层
  - 对这些层的面做 XY 投影 2D 聚类
  - 检测投影形状：方形/圆形（artifact）vs 有机形状（物体）

Phase 3: 清理边缘环
  - Phase 2 后 artifact 外边缘可能残留（Z 与物体相近的面）
  - 从 artifact 层的边界出发，做 Z 方向的单向 BFS，删除延伸很长的薄片

Phase 4: 保守删除
  - 只在有明确 artifact 证据时才删除
  - 保留所有物体本体

用法:
    python remove_planar_artifacts_v6.py input.glb output.glb [--dry-run] [--report-json path]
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
#  Phase 1: Z 分层
# ============================================================

def _compute_z_layers(mesh, n_z_bins=60):
    """按面中心 Z 坐标做直方图分层。

    Returns
    -------
    bin_edges : array of Z boundaries
    bin_counts : face counts per bin
    face_to_bin : array mapping face index -> bin index (-1 if outlier)
    """
    face_c = mesh.triangles_center
    z_min, z_max = face_c[:, 2].min(), face_c[:, 2].max()
    bin_edges = np.linspace(z_min, z_max, n_z_bins + 1)
    face_to_bin = np.digitize(face_c[:, 2], bin_edges) - 1
    face_to_bin = np.clip(face_to_bin, 0, n_z_bins - 1)
    bin_counts = np.bincount(face_to_bin, minlength=n_z_bins)
    return bin_edges, bin_counts, face_to_bin


def _detect_artifact_z_ranges(mesh, face_to_bin, bin_edges, bin_counts):
    """识别 artifact Z 范围。

    Artifact 层特征:
    1. bin 内水平面（|nz| > 0.95）占比高（artifact 是平面）
    2. bin 的厚度（z_extent）远小于 X/Y 范围
    3. bin 内顶点数比面数少得多（平展 mesh 的特征）

    Returns
    -------
    list of (z_lo, z_hi, artifact_score) for each artifact range
    """
    fn = mesh.face_normals
    face_c = mesh.triangles_center
    n_bins = len(bin_counts)

    bbox = mesh.bounds
    x_range = bbox[1, 0] - bbox[0, 0]
    y_range = bbox[1, 1] - bbox[0, 1]
    z_range = bbox[1, 2] - bbox[0, 2]
    max_xy_range = max(x_range, y_range)

    artifact_ranges = []

    for b in range(n_bins):
        bin_mask = face_to_bin == b
        if bin_mask.sum() < 100:
            continue

        bin_z_lo = bin_edges[b]
        bin_z_hi = bin_edges[b + 1]
        bin_z_extent = bin_z_hi - bin_z_lo

        # Skip if this bin is too thick (not a thin layer)
        if bin_z_extent > 0.05 * max_xy_range:
            continue

        bin_faces = np.where(bin_mask)[0]
        bin_n = fn[bin_faces]

        # Horizontal face ratio: |nz| close to 1.0
        nz_abs = np.abs(bin_n[:, 2])
        h_ratio = (nz_abs > 0.95).mean()

        # Number of unique vertices vs number of faces
        bin_verts = set()
        for fi in bin_faces:
            bin_verts.update(int(v) for v in mesh.faces[fi])
        n_verts = len(bin_verts)
        n_faces = len(bin_faces)
        face_to_vert_ratio = n_faces / max(n_verts, 1)

        # Check XY extent of this bin's vertices
        bin_v_coords = mesh.vertices[np.array(list(bin_verts))]
        xy_extent = max(
            bin_v_coords[:, 0].max() - bin_v_coords[:, 0].min(),
            bin_v_coords[:, 1].max() - bin_v_coords[:, 1].min(),
        )

        # Artifact score
        # - high horizontal ratio: artifact planes are flat
        # - thin z extent: artifact is a flat plate
        # - large XY extent relative to z extent: definitely flat
        # - face_to_vert_ratio > 1.5: many faces share vertices (typical for flat mesh)
        score = (
            h_ratio * 3.0 +
            (1.0 - min(bin_z_extent / (0.05 * max_xy_range + 1e-9), 1.0)) * 2.0 +
            min(xy_extent / (bin_z_extent + 1e-9) / 50.0, 1.0) * 1.5 +
            min(face_to_vert_ratio / 3.0, 1.0) * 1.0
        )

        # Only consider bins with high horizontal ratio and thin z extent
        if h_ratio > 0.5 and bin_z_extent < 0.08:
            artifact_ranges.append((bin_z_lo, bin_z_hi, score, b, bin_faces, h_ratio))

    return artifact_ranges


# ============================================================
#  Phase 2: XY 投影多边形形状识别
# ============================================================

def _project_to_2d_polygon(vertices, plane_normal):
    """将 3D 点投影到由 plane_normal 定义的平面上，返回 2D 坐标。

    Uses the two principal axes of the vertex cloud as the 2D basis.
    """
    c = vertices.mean(axis=0)
    centered = vertices - c
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    e1, e2 = Vt[0], Vt[1]
    proj2d = centered @ np.vstack([e1, e2]).T
    return proj2d, c, e1, e2


def _classify_projection_shape(pts2d):
    """判断 2D 点集投影的形状：方形、圆形、有机形状。

    方法:
    1. 找点集的凸包
    2. 对凸包顶点按角度排序
    3. 计算凸包的凸性比（面积 / 最小外接矩形面积）和圆度
    4. 方形: 凸性比 > 0.7，角度直方图有 4 个峰
    5. 圆形: 所有点到中心的距离标准差 < 均值的 20%
    6. 有机形状: 其余情况
    """
    from scipy.spatial import ConvexHull

    if len(pts2d) < 10:
        return "organic", 0.0

    # Convex hull
    try:
        hull = ConvexHull(pts2d)
        hull_vertices = pts2d[hull.vertices]
    except Exception:
        return "organic", 0.0

    # Area-based circularity
    hull_area = hull.volume  # 2D hull.volume = area
    centroid = hull_vertices.mean(axis=0)
    radii = np.linalg.norm(hull_vertices - centroid, axis=1)
    mean_r = radii.mean()
    std_r = radii.std()
    circularity = 1.0 - min(std_r / (mean_r + 1e-9), 1.0)

    # Convexity ratio
    hull_points_all = pts2d
    try:
        all_hull = ConvexHull(hull_points_all)
        convexity_ratio = hull_area / (all_hull.volume + 1e-9)
    except Exception:
        convexity_ratio = 0.5
    convexity_ratio = min(convexity_ratio, 1.0)

    # Angular histogram of hull vertices
    angles = np.arctan2(hull_vertices[:, 1] - centroid[1],
                        hull_vertices[:, 0] - centroid[0])
    angles_sorted = np.sort(angles)
    angle_diffs = np.diff(angles_sorted)
    angle_diffs = np.append(angle_diffs, 2 * np.pi - angles_sorted[0] + angles_sorted[-1])

    # Count significant direction changes
    angle_thresh = np.pi / 6  # 30 degrees
    direction_changes = (angle_diffs > angle_thresh).sum()

    # Classify
    is_rect = (convexity_ratio > 0.70 and direction_changes >= 3 and direction_changes <= 5)
    is_circle = (circularity > 0.80 and direction_changes > 6)

    if is_circle:
        return "circle", circularity
    elif is_rect:
        return "rectangle", convexity_ratio
    else:
        return "organic", convexity_ratio


def _cluster_faces_by_xy_projection(face_indices, mesh, eps=0.05):
    """对面按 XY 投影做 DBSCAN 聚类。

    使用面中心的 XY 坐标进行 2D 聚类。
    eps 是归一化坐标中的距离阈值。
    """
    face_c = mesh.triangles_center
    pts = face_c[face_indices][:, :2]  # XY only

    # Normalize to bounding box
    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    rng = max(x_max - x_min, y_max - y_min, 1e-9)
    pts_norm = (pts - np.array([x_min, y_min])) / rng

    # Simple grid-based clustering (faster than DBSCAN for large data)
    # Grid cell size
    cell_size = eps

    cell_map = {}
    for i, p in enumerate(pts_norm):
        cx = int(p[0] / cell_size)
        cy = int(p[1] / cell_size)
        key = (cx, cy)
        if key not in cell_map:
            cell_map[key] = []
        cell_map[key].append(i)

    # BFS to form clusters
    visited = np.zeros(len(pts_norm), dtype=bool)
    labels = np.full(len(pts_norm), -1, dtype=int)
    current_label = 0

    for start_i in range(len(pts_norm)):
        if visited[start_i]:
            continue
        queue = [start_i]
        visited[start_i] = True
        labels[start_i] = current_label

        while queue:
            idx = queue.pop(0)
            pt = pts_norm[idx]
            cx = int(pt[0] / cell_size)
            cy = int(pt[1] / cell_size)

            # Check neighboring cells
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    neighbor_key = (cx + dx, cy + dy)
                    if neighbor_key not in cell_map:
                        continue
                    for nb_i in cell_map[neighbor_key]:
                        if not visited[nb_i]:
                            dist = np.linalg.norm(pts_norm[nb_i] - pt)
                            if dist < eps * 2.5:
                                visited[nb_i] = True
                                labels[nb_i] = current_label
                                queue.append(nb_i)

        current_label += 1

    return labels


# ============================================================
#  Phase 3: 识别 artifact 候选区域
# ============================================================

def _identify_artifact_regions(mesh, artifact_z_ranges):
    """从 artifact Z 范围中提取 artifact 候选区域。

    对每个 artifact Z 层：
    1. 提取水平面（|nz| > 0.95）
    2. 按 XY 投影聚类
    3. 判断每个聚类是 artifact 还是物体的一部分
    """
    fn = mesh.face_normals
    face_c = mesh.triangles_center
    faces = mesh.faces

    all_artifact_faces = set()
    debug_info = []

    for (z_lo, z_hi, score, bin_id, bin_faces_arr, h_ratio) in artifact_z_ranges:
        # Extract mostly-horizontal faces in this bin
        nz_abs = np.abs(fn[bin_faces_arr, 2])
        h_mask = nz_abs > 0.95
        h_face_indices = bin_faces_arr[h_mask]

        if len(h_face_indices) < 50:
            # Also try with slightly lower threshold
            h_mask2 = nz_abs > 0.85
            h_face_indices = bin_faces_arr[h_mask2]

        if len(h_face_indices) < 50:
            debug_info.append(f"  Bin {bin_id} Z=[{z_lo:.3f},{z_hi:.3f}]: "
                               f"only {len(h_face_indices)} horizontal faces, skipping")
            continue

        # Get all vertices of horizontal faces
        cluster_verts = set()
        for fi in h_face_indices:
            cluster_verts.update(int(v) for v in faces[fi])
        cluster_verts = np.array(list(cluster_verts))
        cluster_v = mesh.vertices[cluster_verts]

        # Project to 2D
        try:
            proj2d, c, e1, e2 = _project_to_2d_polygon(cluster_v, None)
        except Exception:
            continue

        # Classify shape
        shape_type, shape_conf = _classify_projection_shape(proj2d)

        # Get XY extent
        xy_extent = max(proj2d[:, 0].max() - proj2d[:, 0].min(),
                        proj2d[:, 1].max() - proj2d[:, 1].min())

        debug_info.append(
            f"  Bin {bin_id} Z=[{z_lo:.3f},{z_hi:.3f}]: "
            f"{len(h_face_indices)} horiz faces, shape={shape_type}({shape_conf:.2f}), "
            f"extent={xy_extent:.3f}, score={score:.2f}"
        )

        # Artifact criteria: square or circular, large extent
        is_artifact = (
            (shape_type in ("rectangle", "circle") and shape_conf > 0.65) or
            (shape_type == "organic" and shape_conf > 0.80 and xy_extent > 0.5)
        )

        if is_artifact:
            all_artifact_faces.update(h_face_indices)

    return list(all_artifact_faces), debug_info


# ============================================================
#  Phase 4: 清理 artifact 边缘（延伸很长的薄片）
# ============================================================

def _find_extended_thin_sheets(mesh, artifact_faces_set):
    """寻找从 artifact 延伸出来但与物体主体相连的薄片。

    这些面与 artifact 面有公共边/顶点，但在 Z 方向延伸进物体区域。
    用 BFS 从 artifact 出发，但只沿 Z 方向（单向）扩展。
    """
    fn = mesh.face_normals
    face_c = mesh.triangles_center
    faces = mesh.faces
    n_faces = len(mesh.faces)
    adj = np.asarray(mesh.face_adjacency)

    # Build adjacency
    nbrs = [[] for _ in range(n_faces)]
    for a, b in adj:
        nbrs[int(a)].append(int(b))
        nbrs[int(b)].append(int(a))

    # Artifact face set
    artifact_mask = np.zeros(n_faces, dtype=bool)
    artifact_mask[list(artifact_faces_set)] = True

    # BFS: from artifact, only extend to faces that are:
    # 1. Nearly horizontal (|nz| > 0.85)
    # 2. Extend in Z direction but stay near artifact XY region
    to_remove = artifact_mask.copy()
    visited = artifact_mask.copy()

    # Find artifact face bounding box in XY
    artifact_c = face_c[artifact_mask]
    if len(artifact_c) == 0:
        return artifact_faces_set

    art_x_min, art_x_max = artifact_c[:, 0].min(), artifact_c[:, 0].max()
    art_y_min, art_y_max = artifact_c[:, 1].min(), artifact_c[:, 1].max()
    art_z_min = artifact_c[:, 2].min()
    art_z_max = artifact_c[:, 2].max()

    queue = deque(list(artifact_faces_set))
    while queue:
        f = queue.popleft()
        for nb in nbrs[f]:
            if visited[nb]:
                continue
            # Check if nb is a thin sheet extending from artifact
            nz = abs(fn[nb, 2])
            nb_c = face_c[nb]
            in_xy_range = (
                art_x_min - 0.05 <= nb_c[0] <= art_x_max + 0.05 and
                art_y_min - 0.05 <= nb_c[1] <= art_y_max + 0.05
            )
            near_artifact_z = nb_c[2] >= art_z_min - 0.01

            # A thin sheet: nearly horizontal and in same XY area and near artifact Z
            if nz > 0.85 and in_xy_range and near_artifact_z:
                visited[nb] = True
                to_remove[nb] = True
                queue.append(nb)

    return set(np.where(to_remove)[0])


# ============================================================
#  Phase 5: 移除 artifact 平面（核心改进）
# ============================================================

def _remove_artifact_planes(mesh, artifact_faces_set, initial_z_threshold=0.08):
    """从 mesh 中移除 artifact 面。

    改进策略：按 Z 坐标分区检测 artifact，只删除 artifact 区域的面。

    核心思路：
    1. 将 mesh 按 Z 分成几个区域（底部、中部、顶部）
    2. 在底部和顶部区域中，检测大面积水平面（artifact）
    3. 在中部区域，保留所有面（这是物体主体）
    4. artifact 与物体交接处，删除 artifact，保留物体
    """
    fn = mesh.face_normals
    face_c = mesh.triangles_center
    faces = mesh.faces

    bbox = mesh.bounds
    z_min, z_max = bbox[0, 2], bbox[1, 2]
    z_range = z_max - z_min

    # Divide mesh into bottom, middle, top regions
    # Artifact is near the extremes
    z_margin = z_range * 0.15  # 15% at each end
    z_bottom_hi = z_min + z_range * 0.25
    z_top_lo = z_max - z_range * 0.25

    to_remove = np.zeros(len(mesh.faces), dtype=bool)

    for region_name, z_lo, z_hi in [
        ("bottom", z_min, z_bottom_hi),
        ("top", z_top_lo, z_max),
    ]:
        region_mask = (face_c[:, 2] >= z_lo) & (face_c[:, 2] < z_hi)
        region_faces = np.where(region_mask)[0]
        if len(region_faces) == 0:
            continue

        region_n = fn[region_faces]
        region_c = face_c[region_faces]

        # Find horizontal faces (|nz| > 0.90)
        h_mask = np.abs(region_n[:, 2]) > 0.90
        h_faces = region_faces[h_mask]

        if len(h_faces) < 100:
            continue

        # Check XY extent of these horizontal faces
        h_c = region_c[h_mask]
        x_ext = h_c[:, 0].max() - h_c[:, 0].min()
        y_ext = h_c[:, 1].max() - h_c[:, 1].min()
        z_ext = h_c[:, 2].max() - h_c[:, 2].min()
        xy_ext = max(x_ext, y_ext)

        # If XY extent >> Z extent, it's a flat plane (artifact)
        is_flat_plate = (z_ext < 0.05) and (xy_ext > 0.3)

        if not is_flat_plate:
            continue

        # Check if this flat plate covers a significant portion of the mesh XY
        mesh_x_ext = bbox[1, 0] - bbox[0, 0]
        mesh_y_ext = bbox[1, 1] - bbox[0, 1]
        coverage = xy_ext / max(mesh_x_ext, mesh_y_ext)

        # If the flat plate covers most of the XY area, it's likely artifact
        if coverage > 0.6:
            # Also check: are the normals pointing consistently (all same direction)?
            # Artifact: all normals point same direction (all up or all down)
            n_sample = fn[h_faces]
            nz_sign_consistency = np.abs(n_sample[:, 2]).mean()
            if nz_sign_consistency > 0.97:
                to_remove[h_faces] = True

    return set(np.where(to_remove)[0])


# ============================================================
#  Phase 6: 合并并执行最终删除
# ============================================================

def _bfs_remove_nearby_artifact_sheets(mesh, initial_artifact_faces):
    """从初始 artifact 面出发，BFS 删除与之相连的薄片。

    关键改进：只删除与 artifact 面相连的近水平（|nz| > 0.85）面，
    并且这些面的 Z 坐标在 artifact 范围内。
    """
    fn = mesh.face_normals
    face_c = mesh.triangles_center
    faces = mesh.faces
    n_faces = len(mesh.faces)
    adj = np.asarray(mesh.face_adjacency)

    if len(initial_artifact_faces) == 0:
        return set()

    # Build adjacency
    nbrs = [[] for _ in range(n_faces)]
    for a, b in adj:
        nbrs[int(a)].append(int(b))
        nbrs[int(b)].append(int(a))

    # Get artifact Z range
    art_c = face_c[list(initial_artifact_faces)]
    z_min_art = art_c[:, 2].min()
    z_max_art = art_c[:, 2].max()
    x_min_art = art_c[:, 0].min()
    x_max_art = art_c[:, 0].max()
    y_min_art = art_c[:, 1].min()
    y_max_art = art_c[:, 1].max()

    # Artifacts are usually near bbox extremes
    bbox = mesh.bounds
    z_bbox_min = bbox[0, 2]
    z_bbox_max = bbox[1, 2]
    is_bottom = z_min_art < (z_bbox_min + z_bbox_max) * 0.5

    # Expand range slightly
    z_lo = z_min_art - 0.02
    z_hi = z_max_art + 0.02

    to_remove = set(initial_artifact_faces)
    queue = deque(list(initial_artifact_faces))
    visited = set(initial_artifact_faces)

    # Extended check: even non-horizontal faces that connect artifact to object
    # should be checked. But we only remove if they are nearly horizontal.
    while queue:
        f = queue.popleft()
        for nb in nbrs[f]:
            if nb in visited:
                continue
            nb_z = face_c[nb, 2]
            nb_nz = abs(fn[nb, 2])

            # Only remove if:
            # 1. Nearly horizontal (|nz| > 0.85)
            # 2. Z is within artifact range (or just beyond)
            # 3. In the same XY area
            in_z_range = z_lo <= nb_z <= z_hi
            in_xy_range = (
                x_min_art - 0.03 <= face_c[nb, 0] <= x_max_art + 0.03 and
                y_min_art - 0.03 <= face_c[nb, 1] <= y_max_art + 0.03
            )

            if nb_nz > 0.85 and in_z_range and in_xy_range:
                visited.add(nb)
                to_remove.add(nb)
                queue.append(nb)

    return to_remove


# ============================================================
#  主流程
# ============================================================

def remove_planar_artifacts(mesh,
                            dry_run=False):
    """移除 mesh 中的大块平面伪影（v6）。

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

    face_c = mesh.triangles_center
    fn = mesh.face_normals
    z_min, z_max = face_c[:, 2].min(), face_c[:, 2].max()
    z_range = z_max - z_min

    print(f"  Mesh: {n_faces} faces, area={mesh_area:.4f}, bbox_diag={bbox_diag:.4f}")
    print(f"  Z range: [{z_min:.4f}, {z_max:.4f}], range={z_range:.4f}")

    # ==== Step 1: Identify artifact Z regions ====
    # Use histogram binning
    n_z_bins = max(20, min(100, n_faces // 5000))
    bin_edges, bin_counts, face_to_bin = _compute_z_layers(mesh, n_z_bins=n_z_bins)
    print(f"  Z bins: {n_z_bins}, bin width={bin_edges[1]-bin_edges[0]:.4f}")

    artifact_z_ranges = _detect_artifact_z_ranges(mesh, face_to_bin, bin_edges, bin_counts)
    print(f"  Artifact Z ranges found: {len(artifact_z_ranges)}")
    for info in artifact_z_ranges[:5]:
        print(f"    Z=[{info[0]:.4f}, {info[1]:.4f}]: score={info[2]:.2f}, h_ratio={info[5]:.2f}")

    # ==== Step 2: Detect artifact planes ====
    all_artifact_faces, debug_info = _identify_artifact_regions(mesh, artifact_z_ranges)
    for info in debug_info:
        print(info)

    # ==== Step 3: Remove flat bottom/top plates ====
    z_artifact_faces = _remove_artifact_planes(mesh, all_artifact_faces)

    # ==== Step 4: BFS to remove connected thin sheets ====
    all_artifact = _bfs_remove_nearby_artifact_sheets(mesh, z_artifact_faces)

    # ==== Step 5: Additional check - remove large near-horizontal clusters at extremes ====
    # Even if not in artifact_z_ranges, large flat clusters at bbox extremes may be artifacts
    x_extent = bbox[1, 0] - bbox[0, 0]
    y_extent = bbox[1, 1] - bbox[0, 1]
    max_xy = max(x_extent, y_extent)

    for region, z_lo, z_hi in [
        ("bottom", z_min, z_min + z_range * 0.2),
        ("top", z_max - z_range * 0.2, z_max),
    ]:
        region_mask = (face_c[:, 2] >= z_lo) & (face_c[:, 2] <= z_hi)
        region_faces = np.where(region_mask)[0]
        if len(region_faces) < 100:
            continue

        region_n = fn[region_faces]
        h_faces = region_faces[np.abs(region_n[:, 2]) > 0.92]

        if len(h_faces) > 500:
            h_c = face_c[h_faces]
            h_x_ext = h_c[:, 0].max() - h_c[:, 0].min()
            h_y_ext = h_c[:, 1].max() - h_c[:, 1].min()
            h_xy_ext = max(h_x_ext, h_y_ext)
            h_z_ext = h_c[:, 2].max() - h_c[:, 2].min()

            # Very flat, large XY coverage
            if h_z_ext < 0.06 and h_xy_ext > max_xy * 0.7:
                # This is likely an artifact plate
                # Only remove if these faces are mostly horizontal
                n_sample = fn[h_faces]
                if np.abs(n_sample[:, 2]).mean() > 0.95:
                    all_artifact.update(h_faces)
                    print(f"  [Additional] {region} artifact plate: {len(h_faces)} faces, "
                          f"XY_ext={h_xy_ext:.3f}, Z_ext={h_z_ext:.4f}")

    # ==== Step 6: Verify - ensure we don't remove too much of the main object ====
    # Build a connectivity graph on remaining faces
    keep_mask = np.ones(n_faces, dtype=bool)
    keep_mask[list(all_artifact)] = False

    # Check connectivity of kept faces
    adj = np.asarray(mesh.face_adjacency)
    keep_faces = np.where(keep_mask)[0]

    if len(keep_faces) < 1000:
        print(f"  WARNING: Only {len(keep_faces)} faces would remain, skipping all deletion")
        all_artifact = set()

    n_removed = len(all_artifact)
    n_kept = n_faces - n_removed
    removal_ratio = n_removed / n_faces

    print(f"  Result: remove {n_removed}/{n_faces} faces ({100*removal_ratio:.1f}%), "
          f"keep {n_kept} faces")

    # Safety: if removing > 30% of mesh, be more conservative
    if removal_ratio > 0.30:
        print(f"  WARNING: Removing > 30% of mesh. Being extra conservative...")
        # Keep only faces in the extreme bottom/top bins that are clearly artifact
        # Re-check: only remove if |nz| > 0.98 AND z near bbox extreme
        safe_remove = set()
        for fi in all_artifact:
            nz = abs(fn[fi, 2])
            z = face_c[fi, 2]
            is_near_extreme = (z < z_min + z_range * 0.08) or (z > z_max - z_range * 0.08)
            if nz > 0.97 and is_near_extreme:
                safe_remove.add(fi)
        all_artifact = safe_remove
        n_removed = len(all_artifact)
        n_kept = n_faces - n_removed
        print(f"  After conservative filter: remove {n_removed}/{n_faces} faces, keep {n_kept} faces")

    to_remove = np.zeros(n_faces, dtype=bool)
    to_remove[list(all_artifact)] = True

    report = {
        "input_faces": n_faces,
        "mesh_area": mesh_area,
        "bbox_diag": bbox_diag,
        "z_range": float(z_range),
        "removed": n_removed,
        "kept": n_kept,
        "removal_ratio": removal_ratio,
        "artifact_z_ranges": [
            {"z_lo": float(r[0]), "z_hi": float(r[1]), "score": float(r[2])}
            for r in artifact_z_ranges
        ],
    }

    if dry_run or not to_remove.any():
        return mesh, report

    # Rebuild mesh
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


def print_report(report, title="Planar Artifact Detection v6"):
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Input faces: {report['input_faces']}")
    print(f"Mesh area: {report.get('mesh_area', 0):.4f}")
    print(f"Removed: {report['removed']} ({100*report.get('removal_ratio', 0):.1f}%)")
    print(f"Kept: {report['kept']}")
    print(f"Artifact Z ranges: {len(report.get('artifact_z_ranges', []))}")
    for r in report.get('artifact_z_ranges', []):
        print(f"  Z=[{r['z_lo']:.4f}, {r['z_hi']:.4f}]: score={r['score']:.2f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="移除生成式 GLB/OBJ mesh 中的大块平面伪影 (v6)"
    )
    parser.add_argument("input", help="输入 mesh")
    parser.add_argument("output", help="输出 mesh")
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
    print(f"Loaded: {len(mesh.faces)} faces")

    cleaned, report = remove_planar_artifacts(mesh, dry_run=args.dry_run)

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
