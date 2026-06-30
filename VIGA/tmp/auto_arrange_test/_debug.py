
import bpy
from mathutils import Vector

scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == 'MESH' and o.name not in ('Ground', 'Plane')]
meshes.sort(key=lambda o: o.name)
print(f"=== {len(meshes)} meshes ===")
for o in meshes:
    bb_local = list(o.bound_box)
    print(f"\n{o.name}")
    print(f"  location    = {o.location}")
    print(f"  matrix_world loc = {o.matrix_world.translation}")
    print(f"  bound_box (local) {bb_local}")
    world_corners = [o.matrix_world @ Vector(c) for c in o.bound_box]
    xs = [c.x for c in world_corners]
    ys = [c.y for c in world_corners]
    zs = [c.z for c in world_corners]
    print(f"  world X = [{min(xs):.3f}, {max(xs):.3f}]  width={max(xs)-min(xs):.3f}")
    print(f"  world Y = [{min(ys):.3f}, {max(ys):.3f}]")
    print(f"  world Z = [{min(zs):.3f}, {max(zs):.3f}]")
