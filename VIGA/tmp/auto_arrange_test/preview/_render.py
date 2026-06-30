
import bpy
from mathutils import Vector

# Add a top-down orthographic camera that frames all the meshes along X
meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.name not in ('Ground', 'Plane')]
xs, ys, zs = [], [], []
for o in meshes:
    for child in o.children_recursive if o.children_recursive else [o]:
        if child.type == 'MESH':
            for c in child.bound_box:
                w = child.matrix_world @ Vector((c[0], c[1], c[2]))
                xs.append(w.x); ys.append(w.y); zs.append(w.z)
print(f"x range: [{min(xs):.2f}, {max(xs):.2f}]  width={max(xs)-min(xs):.2f}")
print(f"y range: [{min(ys):.2f}, {max(ys):.2f}]")
print(f"z range: [{min(zs):.2f}, {max(zs):.2f}]")
center = ((min(xs)+max(xs))/2, (min(ys)+max(ys))/2, (min(zs)+max(zs))/2)
extent = max(max(xs)-min(xs), max(ys)-min(ys), max(zs)-min(zs))
print(f"center={center}  extent={extent:.2f}")

bpy.ops.object.camera_add(location=(center[0], center[1], center[2]+extent*1.2))
cam = bpy.context.active_object
cam.data.type = 'ORTHO'
cam.data.ortho_scale = extent * 1.3
direction = Vector((center[0], center[1], center[2])) - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
bpy.context.scene.camera = cam

bpy.context.scene.render.resolution_x = 1024
bpy.context.scene.render.resolution_y = 256
bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.samples = 64
bpy.context.scene.render.image_settings.file_format = 'PNG'
bpy.context.scene.render.filepath = __import__("os").path.join(__import__("os").environ.get("RENDER_DIR", "."), "top_view.png")
bpy.ops.render.render(write_still=True)
print("rendered top_view.png")
