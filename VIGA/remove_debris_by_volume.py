#!/usr/bin/env python3
"""Remove floating debris by connected-component bounding-box volume threshold."""
import argparse, numpy as np, trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

def remove_debris_by_volume(mesh_path, out_path, bbox_vol_threshold, dry_run=False):
    m = trimesh.load(mesh_path, force='mesh')
    adj = np.asarray(m.face_adjacency)
    g = csr_matrix(
        (np.ones(len(adj)), (adj[:, 0], adj[:, 1])),
        shape=(len(m.faces), len(m.faces))
    )
    nc, labels = connected_components(g, directed=False)
    sz = np.bincount(labels, minlength=nc)

    keep_fi = []
    remove_info = []
    for ci in np.argsort(-sz):
        s = int(sz[ci])
        fi = np.where(labels == ci)[0]
        all_v = set()
        for fii in fi:
            all_v.update(int(v) for v in m.faces[fii])
        cv = m.vertices[sorted(all_v)]
        bb = cv.max(axis=0) - cv.min(axis=0)
        bb_vol = bb[0] * bb[1] * bb[2]
        cc = cv.mean(axis=0)
        info = dict(s=s, bb=list(bb), vol=bb_vol, centroid=tuple(cc), face_idx=fi)

        if bb_vol < bbox_vol_threshold:
            remove_info.append(info)
        else:
            keep_fi.append(ci)

    total_remove = sum(x['s'] for x in remove_info)
    print(f"Total components: {nc}")
    print(f"Remove threshold: bbox_vol < {bbox_vol_threshold}")
    print(f"Keep: {len(keep_fi)} components ({sum(sz[keep_fi])} faces)")
    print(f"Remove: {len(remove_info)} components ({total_remove} faces)")
    for i, r in enumerate(remove_info):
        print(f"  REMOVE[{i}]: {r['s']:6d} faces, vol={r['vol']:.8f}, "
              f"bbox=[{r['bb'][0]:.4f},{r['bb'][1]:.4f},{r['bb'][2]:.4f}], "
              f"centroid=({r['centroid'][0]:+.3f},{r['centroid'][1]:+.3f},{r['centroid'][2]:+.3f})")

    if dry_run:
        print("\nDry run — no file written.")
        return

    if not remove_info:
        print("\nNothing to remove.")
        return

    keep_mask = np.isin(labels, keep_fi)
    m.update_faces(np.where(keep_mask)[0])
    m.remove_unreferenced_vertices()
    m.export(out_path)
    print(f"\nSaved {len(m.faces)} faces to {out_path}")


def remove_platform_edge_debris(mesh_path, out_path, y_min=-0.220, y_max=-0.208,
                                  face_count_threshold=50, dry_run=False):
    """Remove small disconnected debris pieces at the platform edge y-range.

    Finds all mesh faces whose centroid y falls in [y_min, y_max], groups them
    by topological connectivity (shared edges), and removes groups with fewer
    than face_count_threshold faces.
    """
    m = trimesh.load(mesh_path, force='mesh')
    cen = m.triangles_center

    plat_mask = (cen[:, 1] >= y_min) & (cen[:, 1] <= y_max)
    plat_fi = np.where(plat_mask)[0]
    print(f"Faces in platform range [{y_min}, {y_max}]: {len(plat_fi)}")

    if len(plat_fi) == 0:
        print("No platform-range faces found.")
        return

    # Build adjacency restricted to platform-range faces
    all_fi_set = set(plat_fi)
    adj = np.asarray(m.face_adjacency)
    keep_adj_mask = np.isin(adj[:, 0], plat_fi) & np.isin(adj[:, 1], plat_fi)
    plat_adj = adj[keep_adj_mask]

    # Renumber to consecutive indices
    idx_map = {old: new for new, old in enumerate(plat_fi)}
    src = np.array([idx_map[e] for e in plat_adj[:, 0]])
    dst = np.array([idx_map[e] for e in plat_adj[:, 1]])
    g = csr_matrix(
        (np.ones(len(plat_adj)), (src, dst)),
        shape=(len(plat_fi), len(plat_fi))
    )
    nc, labels = connected_components(g, directed=False)
    sz = np.bincount(labels, minlength=nc)

    remove_labels = []
    remove_info = []
    for ci in np.argsort(-sz):
        s = int(sz[ci])
        local_fi = plat_fi[labels == ci]
        cc = cen[local_fi].mean(axis=0)
        all_v = set()
        for fii in local_fi:
            all_v.update(int(v) for v in m.faces[fii])
        cv = m.vertices[sorted(all_v)]
        bb = cv.max(axis=0) - cv.min(axis=0)
        bb_vol = bb[0] * bb[1] * bb[2]
        info = dict(s=s, bb=list(bb), vol=bb_vol,
                    centroid=(cc[0], cc[1], cc[2]), face_idx=local_fi)

        if s < face_count_threshold:
            remove_labels.append(ci)
            remove_info.append(info)

    total_remove = sum(x['s'] for x in remove_info)
    print(f"Platform sub-components: {nc}")
    print(f"Remove threshold: face_count < {face_count_threshold}")
    print(f"Keep: {nc - len(remove_labels)} sub-components")
    print(f"Remove: {len(remove_info)} sub-components ({total_remove} faces)")
    for i, r in enumerate(remove_info):
        print(f"  REMOVE[{i}]: {r['s']:5d} faces, vol={r['vol']:.8f}, "
              f"bbox=[{r['bb'][0]:.4f},{r['bb'][1]:.4f},{r['bb'][2]:.4f}], "
              f"centroid=({r['centroid'][0]:+.3f},{r['centroid'][1]:+.3f},{r['centroid'][2]:+.3f})")

    if dry_run:
        print("\nDry run — no file written.")
        return

    if not remove_info:
        print("\nNothing to remove.")
        return

    remove_fi = np.concatenate([r['face_idx'] for r in remove_info])
    keep_mask = np.ones(len(m.faces), dtype=bool)
    keep_mask[remove_fi] = False
    m.update_faces(np.where(keep_mask)[0])
    m.remove_unreferenced_vertices()
    m.export(out_path)
    print(f"\nSaved {len(m.faces)} faces to {out_path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Remove floating debris by size threshold')
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--mode', choices=['volume', 'platform_edge'], default='platform_edge')
    p.add_argument('--threshold', type=float, default=0.0005,
                   help='For volume mode: bbox_vol threshold; '
                        'for platform_edge mode: face_count threshold')
    p.add_argument('--y-min', type=float, default=-0.220,
                   help='Platform edge y_min (for platform_edge mode)')
    p.add_argument('--y-max', type=float, default=-0.208,
                   help='Platform edge y_max (for platform_edge mode)')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    if args.mode == 'volume':
        remove_debris_by_volume(args.input, args.output, args.threshold, args.dry_run)
    else:
        remove_platform_edge_debris(
            args.input, args.output,
            y_min=args.y_min, y_max=args.y_max,
            face_count_threshold=int(args.threshold),
            dry_run=args.dry_run
        )
