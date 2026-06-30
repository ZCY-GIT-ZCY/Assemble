"""Create an empty Blender scene template for VIGA agent loop.

The template provides:
- A Camera named "Camera1" at (7, -6, 4) facing origin (matches Description.md)
- A Sun light for default illumination
- 512x512 Cycles GPU rendering settings
- World background at low intensity (so initial render isn't pure black)

Run once to produce data/static_scene/empty_scene.blend:

    blender --background --python make_empty_blend.py -- /path/to/output.blend
"""
import bpy
import os
import sys


def parse_argv():
    if "--" not in sys.argv:
        raise SystemExit("Usage: blender --background --python make_empty_blend.py -- <output.blend>")
    idx = sys.argv.index("--")
    if len(sys.argv) < idx + 2:
        raise SystemExit("Need <output.blend> arg")
    return os.path.abspath(sys.argv[idx + 1])


def main():
    out_path = parse_argv()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    # Camera
    bpy.ops.object.camera_add(location=(7, -6, 4))
    cam = bpy.context.active_object
    cam.name = "Camera1"
    import mathutils
    direction = mathutils.Vector((0.0, 0.0, 0.0)) - mathutils.Vector(cam.location)
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = cam

    # Sun light
    bpy.ops.object.light_add(type='SUN', location=(5, 5, 10))
    sun = bpy.context.active_object
    sun.name = "Sun"
    sun.data.energy = 2.0

    # World background (light gray, not pure black)
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.new(type='ShaderNodeBackground')
    bg.inputs['Strength'].default_value = 0.4
    bg.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    out_node = world.node_tree.nodes.get("World Output")
    if out_node:
        world.node_tree.links.new(bg.outputs['Background'], out_node.inputs['Surface'])

    # Render settings
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.cycles.samples = 256

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    print(f"[OK] Empty scene saved to {out_path}")


if __name__ == "__main__":
    main()