"""Blender script for static scene generator with all-camera rendering."""
import bpy
import os
import sys

if __name__ == "__main__":

    code_fpath = sys.argv[6]  # Path to the code file
    if len(sys.argv) > 7:
        rendering_dir = sys.argv[7] # Path to save the rendering from camera1
    else:
        rendering_dir = None
    if len(sys.argv) > 8:
        save_blend = sys.argv[8] # Path to save the blend file
    else:
        save_blend = None

    # Read and execute the code from the specified file
    with open(code_fpath, "r") as f:
        code = f.read()
    try:
        exec(code)
    except:
        raise ValueError

    if not rendering_dir:
        print("[INFO] No rendering directory provided, skipping rendering.")
        exit(0)
        
        # Enable GPU rendering
    bpy.context.scene.render.engine = 'CYCLES'
    bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'  # or 'OPTIX' if your GPU supports it
    bpy.context.preferences.addons['cycles'].preferences.get_devices()

    # Check and select the GPUs
    for device in bpy.context.preferences.addons['cycles'].preferences.devices:
        if device.type == 'GPU' and not device.use:
            device.use = True

    # Set the rendering device to GPU
    bpy.context.scene.cycles.device = 'GPU'

    # Setting up rendering resolution
    bpy.context.scene.render.resolution_x = 512
    bpy.context.scene.render.resolution_y = 512

    # Set max samples to 1024
    bpy.context.scene.cycles.samples = 512

    # Set color mode to RGB
    bpy.context.scene.render.image_settings.color_mode = 'RGB'

    # render from all the camera, save the rendering to the rendering_dir
    for camera in bpy.data.objects:
        if camera.type == 'CAMERA':
            bpy.context.scene.camera = camera
            bpy.context.scene.render.image_settings.file_format = 'PNG'
            bpy.context.scene.render.filepath = os.path.join(rendering_dir, f'{camera.name}.png')
            bpy.ops.render.render(write_still=True)

    # --- Multi-view post-render for VLM feedback ---
    # Always render 9 fixed-pose cameras arranged on a sphere around the
    # scene's bounding-box center so the generator model receives a
    # consistent set of views every round (5 equatorials + 4 isometric
    # 30° diagonals), plus the active camera as the 10th "user-pov" view.
    # Distance is auto-scaled to the object's bounding box so the object
    # never overflows the frame regardless of how the active camera was
    # posed. Mirrors the convention used by tools/render_glb_preview.py.
    try:
        from mathutils import Vector
        import math as _math

        scene = bpy.context.scene
        active_cam = scene.camera
        if active_cam is None:
            raise RuntimeError("no active camera in scene")

        # 1. Compute scene bounding-box center + extent from all mesh objects.
        #    (Excludes lights, empties, the ground plane, and cameras.)
        min_b = Vector((float('inf'), float('inf'), float('inf')))
        max_b = Vector((float('-inf'), float('-inf'), float('-inf')))
        for obj in bpy.data.objects:
            if obj.type != 'MESH':
                continue
            if obj.name in ('Ground', 'Plane'):
                continue
            for corner in obj.bound_box:
                world_v = obj.matrix_world @ Vector(corner)
                for i in range(3):
                    min_b[i] = min(min_b[i], world_v[i])
                    max_b[i] = max(max_b[i], world_v[i])

        if min_b.x == float('inf'):
            raise RuntimeError("no mesh objects found for bbox")

        center = (min_b + max_b) / 2.0
        extent_range = max(max_b[i] - min_b[i] for i in range(3))
        # 1.5x margin like render_glb_preview, then *1.4 for camera distance.
        # Floor of 3.0 so tiny objects still get a sane working distance.
        # (Bumped from 1.5/2.5 — small scenes were overflowing the frame and
        # the LLM ended up "blind" to its own placements.)
        radius = max(extent_range * 0.5 * 1.5 * 1.4, 3.0)

        def _make_camera(name, loc, look_at):
            bpy.ops.object.camera_add(location=loc)
            cam = bpy.context.active_object
            cam.name = name
            direction = look_at - Vector(loc)
            quat = direction.to_track_quat('-Z', 'Y')
            cam.rotation_euler = quat.to_euler()
            cam.data.lens = active_cam.data.lens
            return cam

        # 9 fixed-pose cameras on a sphere around `center`.
        # azimuth (0=+Y, 90=+X), elevation (0=horizon, +90=straight up).
        # Order matches render_glb_preview.py: 4 cardinals + top, then 4
        # 30°-elevated isometric diagonals at 45/135/225/315°.
        sphere_specs = [
            ("view_00_front",        0.0,    0.0),
            ("view_01_right",        90.0,   0.0),
            ("view_02_back",         180.0,  0.0),
            ("view_03_left",         270.0,  0.0),
            ("view_04_top",          0.0,    60.0),  # 60° not 90° so framing stays clear
            ("view_05_iso_front_rt", 45.0,   30.0),
            ("view_06_iso_back_rt",  135.0,  30.0),
            ("view_07_iso_back_lt",  225.0,  30.0),
            ("view_08_iso_front_lt", 315.0,  30.0),
        ]
        mv_cameras = []
        for name, az_deg, el_deg in sphere_specs:
            az = _math.radians(az_deg)
            el = _math.radians(el_deg)
            offset = Vector((
                radius * _math.cos(el) * _math.sin(az),
                radius * _math.cos(el) * _math.cos(az),
                radius * _math.sin(el),
            ))
            loc = (center.x + offset.x, center.y + offset.y, center.z + offset.z)
            mv_cameras.append(_make_camera(name, loc, center))

        # Ensure the active camera's saved render exists before we overwrite
        # scene.camera. The earlier all-cameras loop already rendered it.
        active_cam_name = active_cam.name

        # Render all 9 multi-view cameras.
        for cam in mv_cameras:
            scene.camera = cam
            scene.render.image_settings.file_format = 'PNG'
            scene.render.filepath = os.path.join(rendering_dir, f'{cam.name}.png')
            bpy.ops.render.render(write_still=True)

        # Cleanup: remove the temporary cameras so they don't pollute the
        # saved .blend state.
        for cam in mv_cameras:
            bpy.data.objects.remove(cam, do_unlink=True)
        # Restore active camera so subsequent renders / saves keep user's choice
        scene.camera = active_cam
        print(f"[multiview] rendered 9 fixed-pose cameras around "
              f"center=({center.x:.2f},{center.y:.2f},{center.z:.2f}) "
              f"radius={radius:.2f} (extent_range={extent_range:.2f}); "
              f"active camera: {active_cam_name}")
    except Exception as mv_err:
        # Multi-view is best-effort: never break the round because of it.
        print(f"[multiview] skipped: {mv_err}")

    # Save the blend file
    if save_blend:
        # Set the save version to 0
        bpy.context.preferences.filepaths.save_version = 0
        # Save the blend file
        bpy.ops.wm.save_as_mainfile(filepath=save_blend)


