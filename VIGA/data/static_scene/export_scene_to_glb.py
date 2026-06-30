"""Export a Blender scene (.blend) to a single .glb file.

Usage:
    blender --background <input.blend> --python export_scene_to_glb.py -- <output.glb>

Exports the full scene (all mesh objects) as a GLB while preserving each
part as a separate named object so render_glb_preview can see them
individually. Does NOT join meshes.
"""
import bpy
import os
import sys


def parse_args():
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Usage: blender --background <input.blend> --python export_scene_to_glb.py -- <output.glb>")
    idx = argv.index("--")
    if len(argv) < idx + 2:
        raise SystemExit("Need <output.glb> argument")
    return os.path.abspath(argv[idx + 1])


def main():
    out_glb = parse_args()
    os.makedirs(os.path.dirname(out_glb), exist_ok=True)

    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    if not meshes:
        raise SystemExit("No mesh objects found in the scene.")

    # Give each mesh a unique name so the GLB keeps them as separate objects
    # rather than collapsing them into the first one with a .001 suffix.
    for i, o in enumerate(meshes):
        o.name = f"Part{i+1:02d}_{o.name.replace('geometry_', 'mesh').split('.')[0]}"

    # Select all meshes (and the EMPTY roots that parent them) so the GLB
    # keeps the original scene hierarchy.
    bpy.ops.object.select_all(action='DESELECT')
    for o in list(bpy.data.objects):
        if o.type == 'MESH' or o.type == 'EMPTY':
            o.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=out_glb,
        export_format='GLB',
        export_apply=False,        # keep hierarchy / world transforms
        export_materials='EXPORT',
        export_texcoords=True,
        export_normals=True,
        export_cameras=False,
        export_lights=False,
        use_selection=True,
    )
    print(f"[OK] Exported GLB ({len(meshes)} meshes) to {out_glb}")


if __name__ == "__main__":
    main()