#!/usr/bin/env python3
"""Remove tiny debris faces by area threshold + optional z-range filter.

Applies to a specified y-range (platform area). Removes all faces whose
area is below the threshold, regardless of connectivity.
"""
import numpy as np, trimesh, argparse

def remove_by_area(mesh_path, out_path, area_thresh, y_min=-0.220, y_max=-0.208,
                   z_min=None, z_max=None, dry_run=False):
    m = trimesh.load(mesh_path, force='mesh')
    areas = m.area_faces
    cen = m.triangles_center

    # Determine mask
    mask = (cen[:,1] >= y_min) & (cen[:,1] <= y_max)
    if z_min is not None:
        mask &= (cen[:,2] >= z_min)
    if z_max is not None:
        mask &= (cen[:,2] <= z_max)

    target_fi = np.where(mask)[0]
    below = target_fi[areas[target_fi] < area_thresh]
    above = target_fi[areas[target_fi] >= area_thresh]

    print(f'Faces in range [{y_min}, {y_max}]' +
          (f', z in [{z_min}, {z_max}]' if z_min is not None else '') +
          f': {len(target_fi)}')
    print(f'  Below threshold (< {area_thresh:.2e}): {len(below)}')
    print(f'  Above threshold: {len(above)}')

    if dry_run:
        print('Dry run — no file written.')
        return

    if len(below) == 0:
        print('Nothing to remove.')
        return

    keep_mask = np.ones(len(m.faces), dtype=bool)
    keep_mask[below] = False
    m.update_faces(np.where(keep_mask)[0])
    m.remove_unreferenced_vertices()
    m.export(out_path)
    print(f'Saved to {out_path} ({len(m.faces)} faces)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--threshold', type=float, default=1e-6)
    p.add_argument('--y-min', type=float, default=-0.220)
    p.add_argument('--y-max', type=float, default=-0.208)
    p.add_argument('--z-min', type=float, default=None)
    p.add_argument('--z-max', type=float, default=None)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    remove_by_area(args.input, args.output, args.threshold,
                   args.y_min, args.y_max, args.z_min, args.z_max, args.dry_run)
