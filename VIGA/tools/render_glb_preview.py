#!/usr/bin/env python3
"""高效GLB渲染预览工具 - 多角度拍摄并拼图

功能:
- 加载单个GLB文件
- 自动设置相机和灯光
- 渲染多个角度的视图
- 将多角度视图拼成一张图片
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


BLENDER_PATH = "/home/chengyu/Research/Loco_Manipulation/GRAIL/imports/blender/blender"


def create_blender_script(glb_path, output_dir, num_angles, image_size, render_engine):
    """创建Blender渲染脚本"""
    
    # 相机配置 - 球坐标 (方位角, 仰角, 距离)
    configs = [
        (0, 0, 5), (90, 0, 5), (180, 0, 5), (270, 0, 5),
        (0, 90, 5),
        (45, 30, 5), (135, 30, 5), (225, 30, 5), (315, 30, 5),
    ][:num_angles]
    
    # 生成相机创建代码
    camera_lines = []
    for idx, (az, el, r) in enumerate(configs):
        az_rad = az * math.pi / 180
        el_rad = el * math.pi / 180
        x = r * math.cos(el_rad) * math.sin(az_rad)
        y = r * math.cos(el_rad) * math.cos(az_rad)
        z = r * math.sin(el_rad)
        camera_lines.append(
            "bpy.ops.object.camera_add(location=({:.4f}, {:.4f}, {:.4f}))\n"
            "cam = bpy.context.active_object\n"
            "cam.name = 'View_{:02d}'\n"
            "direction = Vector((0.0, 0.0, 0.0)) - Vector((cam.location.x, cam.location.y, cam.location.z))\n"
            "quat = direction.to_track_quat('-Z', 'Y')\n"
            "cam.rotation_euler = quat.to_euler()\n"
            "cam.data.lens = 35\n"
            "cameras.append(cam)".format(x, y, z, idx+1)
        )
    camera_code = "\n\n".join(camera_lines)
    
    # 生成渲染代码
    render_lines = []
    for idx in range(num_angles):
        render_lines.append(
            "scene.camera = cameras[{}]\n"
            "scene.render.filepath = os.path.join(OUTPUT_DIR, 'view_{:02d}.png')\n"
            "bpy.ops.render.render(write_still=True)".format(idx, idx+1)
        )
    render_code = "\n".join(render_lines)
    
    # 替换模板中的占位符
    script = _BLENDER_TEMPLATE.replace("__GLB_PATH__", glb_path)
    script = script.replace("__OUTPUT_DIR__", output_dir)
    script = script.replace("__NUM_ANGLES__", str(num_angles))
    script = script.replace("__IMAGE_SIZE__", str(image_size))
    script = script.replace("__RENDER_ENGINE__", render_engine)
    script = script.replace("__CAMERA_CODE__", camera_code)
    script = script.replace("__RENDER_CODE__", render_code)
    
    return script


# Blender脚本模板 - 使用 __XXX__ 作为占位符避免冲突
_BLENDER_TEMPLATE = '''import bpy
import os
import sys
from mathutils import Vector

GLB_PATH = r"__GLB_PATH__"
OUTPUT_DIR = r"__OUTPUT_DIR__"
NUM_ANGLES = __NUM_ANGLES__
IMAGE_SIZE = __IMAGE_SIZE__
RENDER_ENGINE = "__RENDER_ENGINE__"

bpy.ops.wm.read_factory_settings(use_empty=True)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

print("Loading: " + GLB_PATH)
bpy.ops.import_scene.gltf(filepath=GLB_PATH)

imported = list(bpy.context.selected_objects)
if not imported:
    print("ERROR: No objects imported!")
    sys.exit(1)

print("Imported " + str(len(imported)) + " objects")

for obj in imported:
    if obj.type == 'MESH':
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
        break

root = imported[0]
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='MEDIAN')
root.location = (0, 0, 0)

cameras = []
__CAMERA_CODE__
if cameras:
    bpy.context.scene.camera = cameras[0]

# 灰色世界背景
world = bpy.context.scene.world or bpy.data.worlds.new("World")
bpy.context.scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background") or world.node_tree.nodes.new('ShaderNodeBackground')
bg.inputs['Strength'].default_value = 1.0
bg.inputs['Color'].default_value = (0.4, 0.4, 0.4, 1.0)

# 计算物体包围盒
min_bound = Vector((float('inf'), float('inf'), float('inf')))
max_bound = Vector((-float('inf'), -float('inf'), -float('inf')))
for obj in imported:
    if obj.type == 'MESH':
        for v in obj.bound_box:
            world_v = obj.matrix_world @ Vector(v)
            min_bound = Vector((min(min_bound[i], world_v[i]) for i in range(3)))
            max_bound = Vector((max(max_bound[i], world_v[i]) for i in range(3)))

# 包围盒中心
center = (min_bound + max_bound) / 2
# 扩展包围盒到正方体
extent_range = max(max_bound[i] - min_bound[i] for i in range(3))
half_extent = extent_range / 2 * 1.5
d = half_extent * 1.2

# 正方体8个顶点放置点光源
corner_positions = [
    (d, d, d), (d, d, -d), (d, -d, d), (d, -d, -d),
    (-d, d, d), (-d, d, -d), (-d, -d, d), (-d, -d, -d),
]
for i, pos in enumerate(corner_positions):
    world_pos = center + Vector(pos)
    bpy.ops.object.light_add(type='POINT', location=world_pos)
    light = bpy.context.active_object
    light.name = "CornerLight_{}".format(i+1)
    light.data.energy = 80

# 顶部主光源
bpy.ops.object.light_add(type='SUN', location=(0, 0, d * 2 + center.z))
sun = bpy.context.active_object
sun.name = "TopLight"
sun.data.energy = 1.5

print("Lighting complete: 8 corner lights + 1 top light")

scene = bpy.context.scene
scene.render.engine = RENDER_ENGINE
scene.render.resolution_x = IMAGE_SIZE
scene.render.resolution_y = IMAGE_SIZE
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'

if RENDER_ENGINE == 'CYCLES':
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        prefs.get_devices()
        for dev in prefs.devices:
            if dev.type == 'GPU' and not dev.use:
                dev.use = True
        scene.cycles.device = 'GPU'
        scene.cycles.samples = 128
        scene.cycles.use_denoising = True
        print("GPU enabled")
    except:
        scene.cycles.samples = 64
else:
    scene.eevee.taa_render_samples = 8
    scene.eevee.use_gtao = True
    print("EEVEE enabled")

os.makedirs(OUTPUT_DIR, exist_ok=True)
__RENDER_CODE__
print("Done!")
'''


def run_blender_render(glb_path, output_dir, num_angles=9, image_size=512,
                       render_engine='BLENDER_EEVEE_NEXT', blender_path=None):
    """使用Blender渲染GLB文件"""
    
    if blender_path is None:
        blender_path = BLENDER_PATH

    if not os.path.exists(glb_path):
        print("ERROR: GLB not found: " + glb_path)
        return False

    # 创建临时脚本
    script = create_blender_script(glb_path, output_dir, num_angles, image_size, render_engine)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(script)
        script_path = f.name

    try:
        cmd = [blender_path, "--background", "--python", script_path]
        print("Running Blender...")
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            print("Blender error:")
            print(result.stderr[-500:])
            return False

        # 打印最后几行输出
        lines = result.stdout.strip().split('\n')
        for line in lines[-20:]:
            print(line)

        views = sorted(Path(output_dir).glob("view_*.png"))
        print("Generated " + str(len(views)) + " views")
        return len(views) > 0

    except subprocess.TimeoutExpired:
        print("ERROR: Timeout")
        return False
    except Exception as e:
        print("ERROR: " + str(e))
        return False
    finally:
        if os.path.exists(script_path):
            os.unlink(script_path)


def stitch_images(image_dir, output_path, num_images=9, images_per_row=3,
                  padding=10, bg_color=(32, 32, 32)):
    """将多张图片拼接成一张"""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("ERROR: Pillow not installed")
        return False

    views = sorted(Path(image_dir).glob("view_*.png"))
    if not views:
        print("ERROR: No images found")
        return False

    print("Stitching " + str(len(views)) + " images...")

    img = Image.open(views[0]).convert('RGBA')
    w, h = img.size

    rows = (num_images + images_per_row - 1) // images_per_row
    canvas_w = images_per_row * w + (images_per_row + 1) * padding
    canvas_h = rows * h + (rows + 1) * padding

    canvas = Image.new('RGBA', (canvas_w, canvas_h), (*bg_color, 255))

    for i, vp in enumerate(views[:num_images]):
        row = i // images_per_row
        col = i % images_per_row
        x = padding + col * (w + padding)
        y = padding + row * (h + padding)
        im = Image.open(vp).convert('RGBA')
        canvas.paste(im, (x, y), im)

    # 添加标签
    try:
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        except:
            font = ImageFont.load_default()

        for i in range(min(len(views), num_images)):
            row = i // images_per_row
            col = i % images_per_row
            x = padding + col * (w + padding) + 10
            y = padding + row * (h + padding) + 10
            draw.text((x, y), "View " + str(i+1), fill=(255, 255, 255, 255), font=font)
    except:
        pass

    canvas.save(output_path, 'PNG')
    print("Saved: " + output_path)
    return True


def main():
    parser = argparse.ArgumentParser(description="GLB渲染预览工具")
    parser.add_argument("input", help="输入GLB文件")
    parser.add_argument("output", help="输出图片")
    parser.add_argument("-a", "--angles", type=int, default=9, help="角度数量 (默认9)")
    parser.add_argument("-s", "--size", type=int, default=512, help="图片尺寸 (默认512)")
    parser.add_argument("-e", "--engine", choices=['CYCLES', 'BLENDER_EEVEE_NEXT'],
                        default='BLENDER_EEVEE_NEXT', help="渲染引擎")
    parser.add_argument("-b", "--blender", help="Blender路径")
    parser.add_argument("-k", "--keep-views", action="store_true", help="保留视图")

    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    views_dir = output_path.parent / (".temp_" + output_path.stem)

    if not input_path.exists():
        print("ERROR: " + str(input_path) + " not found")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    views_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("GLB 渲染预览工具")
    print("=" * 60)
    print("输入: " + str(input_path))
    print("输出: " + str(output_path))
    print("角度: " + str(args.angles) + ", 尺寸: " + str(args.size) + "x" + str(args.size))
    print("引擎: " + args.engine)
    print("=" * 60)

    success = run_blender_render(
        str(input_path), str(views_dir),
        num_angles=args.angles, image_size=args.size,
        render_engine=args.engine, blender_path=args.blender
    )

    if not success:
        sys.exit(1)

    stitch_images(str(views_dir), str(output_path), num_images=args.angles)

    if not args.keep_views:
        shutil.rmtree(views_dir)
    else:
        print("Views: " + str(views_dir))

    print("完成: " + str(output_path))


if __name__ == "__main__":
    main()
