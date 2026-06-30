
import bpy
scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == 'MESH' and o.name not in ('Ground', 'Plane')]
meshes.sort(key=lambda o: o.name)
print(f"=== {len(meshes)} meshes ===")
for o in meshes:
    bb_min = [min((o.matrix_world @ bpy.types.MeshVertex(c)).co[i] for c in o.bound_box) for i in range(3)]
    bb_max = [max((o.matrix_world @ bpy.types.MeshVertex(c)).co[i] for c in o.bound_box) for i in range(3)]
    print(f"{o.name:<20} loc=({o.location.x:+.3f},{o.location.y:+.3f},{o.location.z:+.3f})  "
          f"bbox_x=[{bb_min[0]:+.3f}, {bb_max[0]:+.3f}]")
