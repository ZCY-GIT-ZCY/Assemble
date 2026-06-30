
import bpy
from mathutils import Vector

scene = bpy.context.scene
# Find top-level (no parent) mesh objects
root_meshes = [o for o in scene.objects if o.type == 'MESH' and o.parent is None and o.name not in ('Ground', 'Plane')]
print(f"=== top-level mesh roots ({len(root_meshes)}) ===")
for o in root_meshes:
    bb = list(o.bound_box)
    xs = [(o.matrix_world @ Vector((c[0], c[1], c[2]))).x for c in bb]
    print(f"{o.name}: location={o.location}, matrix_world.loc={o.matrix_world.translation}, world_x=[{min(xs):.3f},{max(xs):.3f}]")

# All meshes including children
all_meshes = [o for o in scene.objects if o.type == 'MESH' and o.name not in ('Ground', 'Plane')]
print(f"\n=== all meshes ({len(all_meshes)}) ===")
for o in all_meshes:
    bb = list(o.bound_box)
    xs = [(o.matrix_world @ Vector((c[0], c[1], c[2]))).x for c in bb]
    print(f"{o.name}: location={o.location}, parent={o.parent.name if o.parent else None}, world_x=[{min(xs):.3f},{max(xs):.3f}]")
