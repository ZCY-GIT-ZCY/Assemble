#!/usr/bin/env python3
"""VIGA完整自动化Pipeline - 自动并行生成Mesh并组装"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

# 项目路径
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
VIGA_ROOT = PROJECT_ROOT / "VIGA"
sys.path.insert(0, str(VIGA_ROOT / "pipeline"))
sys.path.insert(0, str(VIGA_ROOT))

from gpu_scheduler import GPUScheduler
from hunyuan3d_wrapper import Hunyuan3DWrapper

DEFAULT_API_KEY = "sk-82b25066ee574b5993ace1dc5490fd2c"
BLENDER_PATH = "/home/chengyu/Research/Loco_Manipulation/GRAIL/imports/blender/blender"


def run_cmd(cmd: List[str], desc: str) -> subprocess.CompletedProcess:
    """运行命令"""
    print(f"[{desc}] {' '.join(cmd[:3])}...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[{desc}] 失败: {result.stderr[:500]}")
    return result


def collect_leaves(tree: Dict) -> List[Dict]:
    """收集所有叶子节点"""
    leaves = []
    def walk(node):
        if not node.get("parts"):
            leaves.append(node)
        else:
            for p in node["parts"]:
                walk(p)
    walk(tree)
    return leaves


async def main():
    parser = argparse.ArgumentParser(description="VIGA完整流水线")
    parser.add_argument("-d", "--description", required=True, help="物体描述")
    parser.add_argument("-o", "--output-dir", default="output/viga_result", help="输出目录")
    parser.add_argument("-k", "--api-key", default=DEFAULT_API_KEY, help="API Key")
    parser.add_argument("-g", "--max-gpu", type=int, default=7, help="最大GPU并发")
    parser.add_argument("--tree-json", help="使用已有零件树")
    parser.add_argument("--image-dir", help="使用已有图片目录")
    parser.add_argument("--skip-tree", action="store_true")
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--skip-mesh", action="store_true")
    parser.add_argument("--skip-assembly", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("VIGA 3D重建完整流水线")
    print(f"{'='*60}")
    print(f"描述: {args.description}")
    print(f"输出: {out}")
    print()

    start = time.time()

    # Step 1: GetTree
    tree_path = out / "01_tree" / "part_tree.json"
    
    # 如果指定了已有零件树，使用它
    if args.tree_json:
        src_tree = Path(args.tree_json)
        if src_tree.exists() and src_tree != tree_path:
            tree_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src_tree, tree_path)
            print(f"使用已有零件树: {src_tree}")
    
    if not args.skip_tree and not tree_path.exists():
        tree_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, 
            str(VIGA_ROOT / "text-to-image" / "GetTree.py"),
            "--description", args.description,
            "--output", str(tree_path),
            "--api-key", args.api_key
        ]
        r = run_cmd(cmd, "Step1: GetTree")
        if r.returncode != 0:
            print("GetTree失败!"); return False
    
    if not tree_path.exists():
        print("零件树不存在!"); return False
    
    with open(tree_path) as f:
        tree = json.load(f)
    leaves = collect_leaves(tree)
    print(f"零件树: {tree['name']}, {len(leaves)}个零件")

    # Step 2: GetImage
    img_dir = out / "02_images"
    
    # 如果指定了已有图片目录，使用它
    if args.image_dir:
        src_img_dir = Path(args.image_dir)
        if src_img_dir.exists():
            img_dir.mkdir(parents=True, exist_ok=True)
            for f in src_img_dir.glob("*.png"):
                shutil.copy(f, img_dir / f.name)
            print(f"使用已有图片目录: {src_img_dir}")
    
    if not args.skip_images and not any(img_dir.glob("*.png")):
        img_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(VIGA_ROOT / "text-to-image" / "GetImage.py"),
            "--json", str(tree_path),
            "--output-dir", str(img_dir),
            "--size", "1:1"
        ]
        r = run_cmd(cmd, "Step2: GetImage")
        if r.returncode != 0:
            print("GetImage失败!"); return False
    
    images = {p.stem: p for p in sorted(img_dir.glob("*.png"))}
    print(f"零件图: {len(images)}张")

    # Step 3: Hunyuan3D GPU并行
    mesh_dir = out / "03_meshes"
    if not args.skip_mesh:
        mesh_dir.mkdir(parents=True, exist_ok=True)
        
        image_dict = {pid: str(ip) for pid, ip in images.items()}
        print(f"Step3: 启动{len(image_dict)}个Hunyuan3D任务 (最多{args.max_gpu}并发)...")
        
        scheduler = GPUScheduler(max_concurrent=args.max_gpu)
        wrapper = Hunyuan3DWrapper(output_dir=mesh_dir, scheduler=scheduler)
        
        results = await wrapper.generate_batch(image_dict)
        
        meshes = {}
        for pid, res in results.items():
            if res.status == "success" and res.mesh_path:
                meshes[pid] = Path(res.mesh_path)
                print(f"  [OK] {pid}")
            else:
                print(f"  [FAIL] {pid}: {res.error}")
        
        wrapper.save_results(results, str(mesh_dir / "results.json"))
    else:
        meshes = {p.stem: p for p in sorted(mesh_dir.glob("*.glb"))}
    
    print(f"Mesh: {len(meshes)}个")

    # Step 4: Blender组装 + 渲染
    if not args.skip_assembly:
        asm_dir = out / "04_assembly"
        asm_dir.mkdir(parents=True, exist_ok=True)
        meshes_dst = asm_dir / "meshes"
        meshes_dst.mkdir(exist_ok=True)
        
        for pid, mp in meshes.items():
            if mp.exists():
                shutil.copy(mp, meshes_dst / f"{pid}.glb")
        
        # 4a: 用Blender组装mesh生成combined.glb
        print("Step4a: Blender组装...")
        assemble_script = asm_dir / "assemble.py"
        assemble_script.write_text(_ASSEMBLE_SCRIPT.format(mesh_dir=str(meshes_dst), output=str(asm_dir / "combined.glb")))
        cmd = [BLENDER_PATH, "--background", "--python", str(assemble_script)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"组装失败: {r.stderr[-300:]}")
        
        # 4b: 用render_glb_preview.py渲染多视角黑背景拼图
        if (asm_dir / "combined.glb").exists():
            print("Step4b: 多视角渲染...")
            combined_glb = str(asm_dir / "combined.glb")
            preview_output = str(asm_dir / "final_render.png")
            views_dir = asm_dir / ".temp_views"
            views_dir.mkdir(exist_ok=True)
            
            # 创建渲染脚本
            from tools.render_glb_preview import create_blender_script
            script_content = create_blender_script(
                combined_glb, str(views_dir),
                num_angles=9, image_size=512,
                render_engine='BLENDER_EEVEE_NEXT'
            )
            render_script = asm_dir / "render_preview.py"
            render_script.write_text(script_content)
            
            # 运行渲染
            cmd = [BLENDER_PATH, "--background", "--python", str(render_script)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            
            # 拼图
            if r.returncode == 0:
                from tools.render_glb_preview import stitch_images
                stitch_images(str(views_dir), preview_output, num_images=9)
                # 清理临时视图
                shutil.rmtree(views_dir, ignore_errors=True)
                print(f"渲染完成: {preview_output}")
            else:
                print(f"渲染失败: {r.stderr[-300:]}")

    elapsed = time.time() - start
    print(f"\n完成! 耗时: {elapsed:.1f}s ({elapsed/60:.1f}分钟)")
    print(f"输出: {out}")
    return True


_ASSEMBLE_SCRIPT = '''
import bpy, os, sys
from mathutils import Vector

mesh_dir = "{mesh_dir}"
out_path = "{output}"

bpy.ops.wm.read_factory_settings(use_empty=True)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

objs = {{}}
for f in sorted(os.listdir(mesh_dir)):
    if f.endswith('.glb'):
        bpy.ops.import_scene.gltf(filepath=os.path.join(mesh_dir, f))
        for o in bpy.context.selected_objects:
            if "geometry" in o.name.lower():
                o.name = f.replace(".glb","") + "_" + o.name
                objs[o.name] = o

def bounds(o):
    bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
    return min(c[2] for c in bb), max(c[2] for c in bb)

for o in objs.values(): o.rotation_euler = (0,0,0)

z = 0.1
for key in ["01","02","03"]:
    parts = [o for o in objs.values() if key in o.name]
    if parts:
        mn, _ = bounds(parts[0])
        for o in parts: o.location.z = z - mn
        z += bounds(parts[0])[1] - mn

def mat(o, c, m=0.8, r=0.3):
    m2 = bpy.data.materials.new(name=o.name+"_m")
    m2.use_nodes = True
    n = m2.node_tree.nodes.get("Principled BSDF")
    if n:
        n.inputs["Base Color"].default_value = (*c, 1)
        n.inputs["Metallic"].default_value = m
        n.inputs["Roughness"].default_value = r
    o.data.materials.clear(); o.data.materials.append(m2)

for o in [v for k,v in objs.items() if "01" in k]: mat(o, (0.05,.05,.05), m=0.9)
for o in [v for k,v in objs.items() if "02" in k]: mat(o, (.75,.75,.8), m=1.0)
for o in [v for k,v in objs.items() if "03" in k]:
    mat(o, (.95,.9,.7), m=0, r=0.4)

os.makedirs(os.path.dirname(out_path), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=out_path, use_selection=False)
print(f"Assembled: {{out_path}}")
'''


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
