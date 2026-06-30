
import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.object.select_all(action='DESELECT')
bpy.ops.import_scene.gltf(filepath=__import__("sys").argv[1])

root = bpy.context.selected_objects[0]
print(f"root: {root.name}, location={root.location}")
print(f"root.bound_box:")
for i, c in enumerate(root.bound_box):
    print(f"  [{i}] type={type(c).__name__}  c[0]={c[0]} c[1]={c[1]} c[2]={c[2]}")
    v = Vector((c[0], c[1], c[2]))
    w = root.matrix_world @ v
    print(f"        Vector={(v.x, v.y, v.z)}  world={(w.x, w.y, w.z)}")

# origin_set
bpy.context.view_layer.objects.active = root
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
print("\nAfter origin_set:")
print(f"root.location={root.location}")
for i, c in enumerate(root.bound_box):
    v = Vector((c[0], c[1], c[2]))
    w = root.matrix_world @ v
    print(f"  [{i}] local={(v.x, v.y, v.z)}  world={(w.x, v.y, w.z)}")

# Now children (the geometry_0 mesh inside the root)
children = [c for c in root.children if c.type == 'MESH']
if children:
    print("\nFirst child mesh:")
    for i, c in enumerate(children[0].bound_box):
        v = Vector((c[0], c[1], c[2]))
        w = children[0].matrix_world @ v
        print(f"  [{i}] local={(v.x, v.y, v.z)}  world={(w.x, v.y, w.z)}")
    print(f"  child.location={children[0].location}")
    print(f"  child.matrix_world.loc={children[0].matrix_world.translation}")
