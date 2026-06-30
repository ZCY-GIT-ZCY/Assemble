#!/usr/bin/env python3
"""Find and optionally remove tiny isolated debris at the platform edge."""
import numpy as np, trimesh, sys

m = trimesh.load('clearplane/03_final.glb', force='mesh')
areas = m.area_faces
cen = m.triangles_center

plat_fi = np.where((cen[:,1] >= -0.220) & (cen[:,1] <= -0.208))[0]
plat_set = set(int(x) for x in plat_fi)

TINY = 5e-7
tiny_fi = plat_fi[areas[plat_fi] < TINY]
print(f'Tiny faces (area < {TINY}): {len(tiny_fi)}')
for f in tiny_fi:
    print(f'  face {f}: area={areas[f]:.2e}, cen=({cen[f,0]:+.4f},{cen[f,1]:+.4f},{cen[f,2]:+.4f})')

# Build neighbor map
adj = np.asarray(m.face_adjacency)
neighbors = {i: set() for i in range(len(m.faces))}
for a, b in adj:
    neighbors[a].add(b)
    neighbors[b].add(a)

# BFS from each tiny face, only traversing plat_fi
from collections import deque
seen = set()
clusters = []
for seed in tiny_fi:
    s = int(seed)
    if s in seen:
        continue
    q = deque([s])
    cluster = set()
    while q:
        cur = q.popleft()
        if cur in seen or cur not in plat_set:
            continue
        cluster.add(cur)
        seen.add(cur)
        for nb in neighbors[cur]:
            if nb not in seen and nb in plat_set:
                q.append(nb)
    clusters.append(cluster)

print(f'\nClusters found: {len(clusters)}')
total_tiny_in_clusters = sum(len(c) for c in clusters)
print(f'Total faces in clusters: {total_tiny_in_clusters}')
for i, c in enumerate(clusters):
    status = 'SMALL (removable)' if len(c) <= 20 else 'LARGE (keep)'
    print(f'  Cluster {i}: {len(c)} faces, centroid=({cen[list(c),0].mean():+.4f},{cen[list(c),1].mean():+.4f},{cen[list(c),2].mean():+.4f}) -- {status}')
