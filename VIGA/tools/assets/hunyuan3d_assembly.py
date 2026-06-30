"""Hunyuan3D Assembly MCP Server.

Provides the 'import_hunyuan3d_object' tool that lets the Generator agent pull
pre-generated GLB files (e.g. from local Hunyuan3D-2.1) into the Blender scene
and place them at user-specified locations / rotations / scales.

This is the local-CLI counterpart to tools/assets/meshy.py: instead of calling
the Meshy API at runtime, the agent uses GLBs that we have already produced
through pipeline/run_mesh.py.

Workflow expected by the Generator:

    1. Plan with initialize_plan (mention the GLBs you will import).
    2. Call import_hunyuan3d_object(part_id="01", location=[x,y,z], scale=1.0)
       one or more times to bring the local GLBs into the scene.
    3. Use execute_and_evaluate to do fine-grained layout / lighting tweaks.
    4. Verifier uses investigator.py (focus / set_camera / etc.) to check.
    5. Generator ends with the 'end' tool from generator_base.py.
"""

import os
import shutil
import sys
from typing import Dict, List, Optional, Union

from mcp.server.fastmcp import FastMCP

# Tool configuration
import_hunyuan3d_object_tool: Dict[str, object] = {
    "type": "function",
    "function": {
        "name": "import_hunyuan3d_object",
        "description": (
            "Import a pre-generated Hunyuan3D GLB into the current Blender scene and place it. "
            "GLBs live in <assets_dir>/<part_id>.glb. "
            "IMPORTANT — the tool UNCONDITIONALLY auto-places each new part on a separate +X "
            "grid slot (step = 8m, so 0m / 8m / 16m / ...) so all parts are visible side-by-side "
            "and NEVER overlap at the origin. Any `location=[x,y,z]` you pass is recorded and "
            "reported back, but is IGNORED for placement — the grid slot is always used. "
            "This guarantees you can see every imported part in the renders, no matter what. "
            "After all parts are imported, call execute_and_evaluate to reposition them into "
            "their final assembly (e.g. vertical stack: bottom at z=0, then base_top_z, then "
            "stem_top_z). Each call returns the part's world_bbox AND its grid-slot location "
            "so you know its size and current world position."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "part_id": {
                    "type": "string",
                    "description": (
                        "Identifier of the part. The tool looks for "
                        "<assets_dir>/<part_id>.glb. part_id may also be a filename "
                        "without extension; in that case it is resolved as-is."
                    ),
                },
                "location": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        "Preferred world-space [x, y, z] translation in meters. RECORDED but "
                        "IGNORED for placement — the part is always placed on the next +X grid "
                        "slot (step = 8m). Pass this anyway so the tool can report it back; "
                        "use execute_and_evaluate afterwards to reposition the part to this "
                        "(or any) location."
                    ),
                },
                "rotation_euler": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Euler XYZ rotation in radians. Default [0, 0, 0].",
                },
                "scale": {
                    "oneOf": [
                        {"type": "number"},
                        {"type": "array", "items": {"type": "number"}}
                    ],
                    "description": "Scale factor. Can be a single number (uniform scale) or [sx, sy, sz] list. Default 1.0.",
                },
                "name": {
                    "type": "string",
                    "description": "Optional override for the imported object's root name. Default = part_id.",
                },
            },
            "required": ["part_id"],
        },
    },
}


mcp = FastMCP("hunyuan3d-assembly")

# Globals populated by `initialize`
_state: Dict[str, object] = {
    "assets_dir": None,
    "blender_file": None,
    "blender_save": None,
    "_scene_cleared": False,
}


def _resolve_glb_path(part_id: str, assets_dir: str) -> Optional[str]:
    """Find the GLB file for the given part_id, trying several naming conventions."""
    candidates = [
        os.path.join(assets_dir, f"{part_id}.glb"),
        os.path.join(assets_dir, part_id),
    ]
    for c in candidates:
        if os.path.exists(c) and c.lower().endswith(".glb"):
            return c
        if os.path.exists(c) and os.path.isdir(c):
            glbs = sorted([p for p in os.listdir(c) if p.lower().endswith(".glb")])
            if glbs:
                return os.path.join(c, glbs[0])
    return None


def _execute_blender_import(glb_path: str, name: str, location: List[float],
                            rotation_euler: List[float], scale: float,
                            blender_file: str, save_blend: Optional[str],
                            clear_first: bool) -> Dict[str, object]:
    """Run a Blender background script that imports the GLB and applies transforms.

    Mirrors the approach used in tools/blender/exec.py: write a small script,
    invoke Blender with --background, and parse stdout for a JSON status line.
    """
    blender_command = _state.get("blender_command", "/home/chengyu/Research/Loco_Manipulation/GRAIL/imports/blender/blender")
    blender_script = os.path.join(os.path.dirname(__file__), "blender_template.py")

    code = f'''
import bpy
import json
import os
import sys
from mathutils import Vector

GLB_PATH = "{glb_path}"
ROOT_NAME = "{name}"
LOCATION = {list(location)}
ROTATION = {list(rotation_euler)}
SCALE = {scale}
CLEAR_FIRST = {clear_first}

# Always keep Camera1 / Sun so the agent has a working camera.
# On the very first import, also strip any "leftover" non-template objects
# (e.g. previous scene contamination). Subsequent imports preserve everything
# the agent has placed, matching standard GLB import behavior.
keep = {{"Camera1", "Sun"}}
if CLEAR_FIRST:
    to_delete = [o for o in list(bpy.data.objects) if o.name not in keep]
    bpy.ops.object.select_all(action='DESELECT')
    for o in to_delete:
        o.select_set(True)
    if to_delete:
        bpy.ops.object.delete(use_global=False)

if not os.path.exists(GLB_PATH):
    print("IMPORT_RESULT:" + json.dumps({{"status": "error", "error": "GLB not found: " + GLB_PATH}}))
    sys.exit(0)

before = set(o.name for o in bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=GLB_PATH)
imported = list(bpy.data.objects)
new_objs = [o for o in imported if o.name not in before]
if not new_objs:
    print("IMPORT_RESULT:" + json.dumps({{"status": "error", "error": "No objects imported"}}))
    sys.exit(0)

# Find the imported root: the one whose parent is not in the new set
root = None
for o in new_objs:
    if o.parent not in new_objs:
        root = o
        break
if root is None:
    root = new_objs[0]

# Flatten: if root is an EMPTY (typical for GLB exported with a "world" wrapper),
# promote the mesh children to top-level objects, delete the EMPTY, and use the
# mesh as the new root. This way the part can be addressed by name directly via
# bpy.data.objects.get("01") and its bound_box / matrix_world behave intuitively.
if root.type == 'EMPTY':
    mesh_children = [c for c in root.children if c.type == 'MESH']
    if mesh_children:
        # If multiple meshes, parent them under the FIRST mesh so they still
        # move together when we set the new root's transform.
        new_root = mesh_children[0]
        for mc in mesh_children[1:]:
            # Re-parent to new_root, preserve world transform
            mw = mc.matrix_world.copy()
            mc.parent = new_root
            mc.matrix_parent_inverse = new_root.matrix_world.inverted()
            mc.matrix_world = mw
        # Also re-parent any non-MESH children (e.g. empty placeholders)
        for ch in list(root.children):
            if ch.type != 'MESH':
                mw = ch.matrix_world.copy()
                ch.parent = new_root
                ch.matrix_parent_inverse = new_root.matrix_world.inverted()
                ch.matrix_world = mw
        # Promote new_root: clear its parent so it becomes top-level
        mw = new_root.matrix_world.copy()
        new_root.parent = None
        new_root.matrix_world = mw
        # Delete the EMPTY root now that children are detached.
        # NOTE: update new_objs FIRST so the loop below doesn't hold a stale
        # reference to the now-deleted root (which causes
        # "StructRNA of type Object has been removed").
        new_objs = [o for o in new_objs if o.name != root.name and o != root]
        bpy.data.objects.remove(root, do_unlink=True)
        root = new_root

# Set origin to geometry center for ALL imported meshes (makes transforms intuitive)
bpy.ops.object.select_all(action='DESELECT')
for o in new_objs:
    if o.type == 'MESH':
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
bpy.ops.object.select_all(action='DESELECT')

# Apply the requested transform on the root
root.name = ROOT_NAME
root.location = Vector(LOCATION)
root.rotation_euler = ROTATION
# SCALE may be a scalar float, or a list/tuple of one float (uniform), or a
# 3-vector. Convert to a proper 3-tuple for Blender's bpy_struct scale setter.
if isinstance(SCALE, (list, tuple)):
    if len(SCALE) == 1:
        s = float(SCALE[0])
        scale_vec = (s, s, s)
    else:
        scale_vec = (float(SCALE[0]), float(SCALE[1]), float(SCALE[2]))
else:
    s = float(SCALE)
    scale_vec = (s, s, s)
root.scale = scale_vec

# Compute world bbox for the user
import mathutils
bbox_corners = []
for o in new_objs:
    if o.type == 'MESH':
        for c in o.bound_box:
            bbox_corners.append(o.matrix_world @ Vector(c))
if bbox_corners:
    xs = [c.x for c in bbox_corners]
    ys = [c.y for c in bbox_corners]
    zs = [c.z for c in bbox_corners]
    bbox = {{"min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)]}}
else:
    bbox = None

print("IMPORT_RESULT:" + json.dumps({{
    "status": "success",
    "name": ROOT_NAME,
    "imported_count": len(new_objs),
    "bbox": bbox,
}}))

SAVE_BLEND = {repr(save_blend)}
if SAVE_BLEND:
    os.makedirs(os.path.dirname(SAVE_BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=SAVE_BLEND)
'''

    script_path = os.path.join(assets_dir := str(_state["assets_dir"]), f"_import_{name}.py")
    os.makedirs(os.path.dirname(script_path), exist_ok=True)
    with open(script_path, "w") as f:
        f.write(code)

    cmd = [
        blender_command,
        "--background", blender_file,     # already passed in from caller; leave as-is
        "--python", script_path,
    ]
    import subprocess
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    out = proc.stdout + "\n" + proc.stderr
    # Parse the IMPORT_RESULT line
    import json as _json
    for line in out.splitlines():
        if line.startswith("IMPORT_RESULT:"):
            try:
                return _json.loads(line[len("IMPORT_RESULT:"):])
            except Exception as e:
                return {"status": "error", "error": f"Parse error: {e}; raw={line}"}
    return {"status": "error", "error": f"Blender exit {proc.returncode}; tail={out[-400:]}"}


@mcp.tool()
def initialize(args: Dict[str, object]) -> Dict[str, object]:
    """Initialize the Hunyuan3D assembly tool with paths and assets dir."""
    raw_assets = args.get("assets_dir", "")
    _state["assets_dir"] = os.path.abspath(raw_assets) if raw_assets else ""
    _state["blender_file"] = os.path.abspath(args.get("blender_file") or "")
    _state["blender_save"] = os.path.abspath(args.get("blender_save")) if args.get("blender_save") else None
    _state["blender_command"] = args.get("blender_command") or os.environ.get(
        "BLENDER_COMMAND", "/home/chengyu/Research/Loco_Manipulation/GRAIL/imports/blender/blender"
    )
    return {
        "status": "success",
        "output": {
            "text": [f"Hunyuan3D assembly ready; assets_dir={_state['assets_dir']}"],
            "tool_configs": [import_hunyuan3d_object_tool],
        },
    }


@mcp.tool()
def import_hunyuan3d_object(
    part_id: str = "",
    location: Optional[List[float]] = None,
    rotation_euler: List[float] = [0, 0, 0],
    scale: Union[float, List[float], None] = 1.0,
    name: str = "",
) -> Dict[str, object]:
    """Import a GLB from assets_dir/<part_id>.glb into the Blender scene.

    The returned world_bbox is in world coordinates AFTER the requested
    transform is applied, so the agent can use it to decide where the part
    should sit relative to other parts. By default each new part is placed
    on the next +X grid slot (4m apart, y=z=0) so the agent can see every
    part side-by-side in the renders. After all parts are imported the agent
    is expected to call execute_and_evaluate to move them into the final
    assembly positions.

    If `location` is omitted or equals [0,0,0], the part is auto-placed on
    the grid. Pass an explicit `location` to override and place the part
    directly (e.g. on top of another part).
    """
    if not part_id:
        return {"status": "error", "output": {"text": ["part_id is required"]}}
    if not _state.get("assets_dir"):
        return {"status": "error", "output": {"text": ["Hunyuan3D assembly not initialized; missing assets_dir"]}}
    if not _state.get("blender_file") or not os.path.exists(str(_state["blender_file"])):
        return {"status": "error", "output": {"text": [f"blender_file missing: {_state.get('blender_file')}"]}}

    glb_path = _resolve_glb_path(part_id, str(_state["assets_dir"]))
    if not glb_path:
        return {"status": "error", "output": {"text": [f"No GLB found for part_id={part_id} under {_state['assets_dir']}"]}}

    # Spacing strategy: ALWAYS auto-place each newly imported part on the
    # next +X grid slot so all parts remain physically separated in the scene
    # and the generator model can clearly see every part in the renders,
    # regardless of whether the agent passed location=[0,0,0] or some other
    # value. This is critical — without it the agent repeatedly stacks parts
    # at the origin and the bbox of later imports fully hides earlier imports.
    # The agent's preferred location is reported back so it can use it in a
    # later execute_and_evaluate call.
    auto_placed = True
    grid_step_m = float(_state.get("_grid_step_m", 8.0))
    requested_location = (
        list(location) if location is not None else [0.0, 0.0, 0.0]
    )
    idx = int(_state.get("_import_count", 0))
    location = [idx * grid_step_m, 0.0, 0.0]  # default slot
    if location is None:
        location = [0.0, 0.0, 0.0]

    obj_name = name or part_id
    # Only clear the scene on the first import; subsequent imports additively
    # place new parts alongside what was imported before.
    clear_first = not bool(_state.get("_scene_cleared"))
    res = _execute_blender_import(
        glb_path=glb_path,
        name=obj_name,
        location=list(location),
        rotation_euler=list(rotation_euler),
        scale=float(scale),
        blender_file=str(_state["blender_file"]),
        save_blend=_state.get("blender_save"),
        clear_first=clear_first,
    )
    if res.get("status") == "success":
        _state["_scene_cleared"] = True
        bbox = res.get("bbox") or {}
        bmin = bbox.get("min") or [0, 0, 0]
        bmax = bbox.get("max") or [0, 0, 0]
        size_z = (bmax[2] - bmin[2]) if bmax and bmin else 0.0
        size_x = (bmax[0] - bmin[0]) if bmax and bmin else 0.0
        size_y = (bmax[1] - bmin[1]) if bmax and bmin else 0.0
        center_x = (bmax[0] + bmin[0]) / 2 if bmax and bmin else 0.0
        center_y = (bmax[1] + bmin[1]) / 2 if bmax and bmin else 0.0
        next_top_z = bmax[2] if bmax else 0.0
        # Increment grid counter so the NEXT default-location import lands on
        # the next grid slot along +X. The grid is now unconditional (every
        # import is auto-placed) so the counter always advances.
        if auto_placed:
            _state["_import_count"] = int(_state.get("_import_count", 0)) + 1
        placement_hint = (
            f"[PLACEMENT HINT] '{obj_name}' world bbox = {bbox}; "
            f"size ~ ({size_x:.2f} x {size_y:.2f} x {size_z:.2f}); "
            f"bottom at z = {bmin[2]:.2f}, top at z = {next_top_z:.2f}. "
            f"This part was AUTO-PLACED on +X grid slot N={_state.get('_import_count', 0) - 1} "
            f"at x={location[0]:.2f}m so every part remains visible. "
            f"Use execute_and_evaluate to reposition it to its final "
            f"assembly position (e.g. o.location = (x, y, z)). "
            f"For vertical stacking, use z = previous_top_z. "
            f"To place parts side-by-side, offset x or y by at least {max(size_x, size_y):.2f}."
        )
        auto_msg = (
            f" (auto-placed on +X grid slot N={_state.get('_import_count', 0) - 1} at "
            f"x={location[0]:.2f}m; agent-requested location={requested_location} was IGNORED "
            f"to keep all parts visible — reposition in execute_and_evaluate)"
            if auto_placed
            else ""
        )
        return {
            "status": "success",
            "output": {
                "text": [
                    f"Imported {res.get('imported_count')} object(s) from {glb_path} as '{obj_name}'{auto_msg}. "
                    f"location={list(location)} rotation={list(rotation_euler)} scale={scale}. "
                    f"world_bbox={res.get('bbox')}.",
                    placement_hint,
                ],
            },
        }
    return {"status": "error", "output": {"text": [f"Import failed: {res.get('error')}"]}}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()