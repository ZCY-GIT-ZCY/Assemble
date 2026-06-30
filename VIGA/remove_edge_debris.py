#!/usr/bin/env python3
"""Remove platform edge debris by iterative boundary peeling.

Repeatedly removes the outermost layer of tiny faces at the platform edge
until no more tiny faces remain on the boundary.
"""
import numpy as np, trimesh, argparse

def iterative_peel(mesh_path, out_path, area_thresh, y_min=-0.220, y_max=-0.208,
                   max_iters=50, dry_run=False):
    m = trimesh.load(mesh_path, force='mesh')
    areas = m.area_faces
    cen = m.triangles_center

    plat_fi = np.where((cen[:,1] >= y_min) & (cen[:,1] <= y_max))[0]
    plat_set = set(int(x) for x in plat_fi)
    print(f'Platform-range faces: {len(plat_fi)}')

    adj = np.asarray(m.face_adjacency)
    neighbors = {i: set() for i in range(len(m.faces))}
    for a, b in adj:
        neighbors[a].add(b)
        neighbors[b].add(a)

    remaining = set(int(x) for x in plat_fi)
    removed = []
    iteration = 0

    while iteration < max_iters:
        below = np.array([x for x in remaining if areas[x] < area_thresh])
        if len(below) == 0:
            print(f'No more below-threshold faces. Stopping.')
            break

        # Boundary = below-threshold faces with at least one below-threshold neighbor
        boundary = [f for f in below
                    if any(nb in remaining and areas[nb] < area_thresh for nb in neighbors[f])]

        if not boundary:
            # No boundary layer — only isolated below-threshold faces, remove them too
            boundary = list(below)

        for f in boundary:
            remaining.discard(f)
        removed.extend(boundary)
        iteration += 1
        print(f'  Iter {iteration}: removed {len(boundary)}, total={len(removed)}, remaining={len(remaining)}')

    print(f'\nTotal: {len(removed)} faces removed in {iteration} iterations')
    print(f'Remaining platform faces: {len(remaining)}')

    if dry_run:
        return removed, list(remaining)

    if not removed:
        print('Nothing to remove.')
        return [], list(remaining)

    keep_mask = np.ones(len(m.faces), dtype=bool)
    keep_mask[removed] = False
    m.update_faces(np.where(keep_mask)[0])
    m.remove_unreferenced_vertices()
    m.export(out_path)
    print(f'Saved to {out_path} ({len(m.faces)} faces)')
    return removed, list(remaining)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--threshold', type=float, default=1e-6)
    p.add_argument('--y-min', type=float, default=-0.220)
    p.add_argument('--y-max', type=float, default=-0.208)
    p.add_argument('--max-iters', type=int, default=50)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    iterative_peel(args.input, args.output, args.threshold, args.y_min, args.y_max,
                   args.max_iters, args.dry_run)
