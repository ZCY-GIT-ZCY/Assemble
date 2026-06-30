"""
VIGA 3D重建流水线入口

完整流程：
1. LLM生成零件树 (GetTree)
2. T2I生成零件图 (GetImage)
3. Hunyuan3D本地生成mesh (GPU调度)
4. VIGA Agent Loop组装渲染

用法:
    python main.py --description "一辆玩具汽车" --output-dir output/toy_car
    python main.py --tree-json tree.json --image-dir images/ --output-dir output/result
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VIGA_ROOT = PROJECT_ROOT / "VIGA"
sys.path.insert(0, str(VIGA_ROOT / "pipeline"))
sys.path.insert(0, str(VIGA_ROOT))

from pipeline.gpu_scheduler import GPUScheduler, get_scheduler
from pipeline.hunyuan3d_wrapper import Hunyuan3DWrapper, MeshResult
# SuchuangImage 在 subprocess 调用 GetImage.py 时已经处理，不需要在这里导入


# ============== 配置 ==============

DEFAULT_DEEPSEEK_API_KEY = "YOUR_API_KEY_HERE"  # 可在环境变量覆盖
DEFAULT_OUTPUT_DIR = "output/reconstruction"
MAX_GPU_CONCURRENT = 7
HUNYUAN_TIMEOUT = 600  # 10分钟


# ============== 流水线状态 ==============

@dataclass
class PipelineState:
    """流水线执行状态"""
    description: str
    output_dir: Path
    start_time: datetime = field(default_factory=datetime.now)
    
    # 中间结果
    tree_json: Optional[Path] = None
    overview_image: Optional[Path] = None
    part_images: Dict[str, Path] = field(default_factory=dict)
    part_meshes: Dict[str, Path] = field(default_factory=dict)
    
    # 错误记录
    errors: List[str] = field(default_factory=list)
    
    @property
    def duration(self) -> float:
        return (datetime.now() - self.start_time).total_seconds()


# ============== 步骤1: 生成零件树 ==============

def generate_part_tree(description: str, output_dir: Path, api_key: Optional[str] = None) -> Path:
    """调用GetTree生成零件树"""
    print("\n" + "="*60)
    print("步骤1: 生成零件树")
    print("="*60)
    
    tree_dir = output_dir / "01_tree"
    tree_dir.mkdir(parents=True, exist_ok=True)
    
    # 使用GetTree.py
    tree_path = tree_dir / "part_tree.json"
    
    key = api_key or DEFAULT_DEEPSEEK_API_KEY
    
    cmd = [
        sys.executable,
        str(VIGA_ROOT / "text-to-image" / "GetTree.py"),
        "--description", description,
        "--output", str(tree_path),
        "--api-key", key
    ]
    
    print(f"命令: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"GetTree failed: {result.stderr}")
    
    if not tree_path.exists():
        raise RuntimeError(f"Tree file not created: {tree_path}")
    
    print(f"零件树已生成: {tree_path}")
    
    # 打印树结构
    with tree_path.open("r", encoding="utf-8") as f:
        tree_data = json.load(f)
    _print_tree(tree_data)
    
    return tree_path


def _print_tree(data: Dict, indent: int = 0):
    """打印树结构"""
    name = data.get("name", "Unknown")
    desc = data.get("description", "")[:50]
    print("  " * indent + f"- {name}: {desc}...")
    
    for part in data.get("parts", []):
        _print_tree(part, indent + 1)


def collect_leaf_parts(tree_data: Dict) -> List[Dict]:
    """收集所有叶子节点"""
    leaf_parts = []
    
    def walk(node: Dict):
        children = node.get("parts", [])
        if not children:
            leaf_parts.append(node)
        else:
            for child in children:
                walk(child)
    
    walk(tree_data)
    return leaf_parts


# ============== 步骤2: 生成零件图 ==============

async def generate_part_images(tree_path: Path, output_dir: Path, size: str = "3:2") -> Dict[str, Path]:
    """调用GetImage生成零件图"""
    print("\n" + "="*60)
    print("步骤2: 生成零件图")
    print("="*60)
    
    image_dir = output_dir / "02_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    
    # 使用GetImage.py生成
    cmd = [
        sys.executable,
        str(VIGA_ROOT / "text-to-image" / "GetImage.py"),
        "--json", str(tree_path),
        "--output-dir", str(image_dir),
        "--size", size,
        "--multi-view"
    ]
    
    print(f"命令: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"GetImage failed: {result.stderr}")
    
    print(result.stdout)
    
    # 收集生成的图片
    part_images = {}
    for img_path in sorted(image_dir.glob("*.png")):
        part_id = img_path.stem
        part_images[part_id] = img_path
    
    print(f"已生成 {len(part_images)} 张零件图")
    
    return part_images


# ============== 步骤3: 生成3D Mesh ==============

async def generate_3d_meshes(
    part_images: Dict[str, Path],
    output_dir: Path,
    max_concurrent: int = MAX_GPU_CONCURRENT
) -> Dict[str, Path]:
    """使用Hunyuan3D生成3D mesh"""
    print("\n" + "="*60)
    print("步骤3: 生成3D Mesh (Hunyuan3D)")
    print("="*60)
    
    mesh_dir = output_dir / "03_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    
    if not part_images:
        print("没有零件图需要生成mesh")
        return {}
    
    # 创建调度器和wrapper
    scheduler = GPUScheduler(max_concurrent=max_concurrent)
    wrapper = Hunyuan3DWrapper(output_dir=mesh_dir, scheduler=scheduler, timeout=HUNYUAN_TIMEOUT)
    
    # 准备输入：part_id -> image_path
    image_dict = {
        part_id: str(img_path)
        for part_id, img_path in part_images.items()
    }
    
    print(f"开始批量生成 {len(image_dict)} 个mesh...")
    print(f"最大并发: {max_concurrent}")
    print(f"输出目录: {mesh_dir}")
    
    # 注意：调度器会自动启动调度循环，不需要手动start()
    
    try:
        # 并发生成
        results = await wrapper.generate_batch(image_dict)
        
        # 收集成功的mesh路径
        meshes = {}
        success_count = 0
        
        for part_id, result in results.items():
            if result.status == "success" and result.mesh_path:
                meshes[part_id] = Path(result.mesh_path)
                success_count += 1
                print(f"  [OK] {part_id}: {result.mesh_path} ({result.duration_seconds:.1f}s)")
            else:
                print(f"  [FAIL] {part_id}: {result.error}")
        
        print(f"\nMesh生成完成: {success_count}/{len(results)} 成功")
        
        # 保存结果
        result_file = mesh_dir / "generation_results.json"
        wrapper.save_results(results, str(result_file))
        
        return meshes
    finally:
        pass  # 调度器会自动停止


# ============== 步骤4: VIGA Agent Loop组装 ==============

# Default Blender binary (only one available on this host).
DEFAULT_BLENDER_BINARY = "/home/chengyu/Research/Loco_Manipulation/GRAIL/imports/blender/blender"

# Qwen-VL via DashScope (OpenAI-compatible endpoint)
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def run_viga_assembly(
    meshes: Dict[str, Path],
    tree_path: Path,
    output_dir: Path,
    blender_command: Optional[str] = None,
    model: str = "qwen-vl-max",
    api_key: Optional[str] = None,
    api_base_url: Optional[str] = None,
    max_rounds: int = 20,
    target_image: Optional[Path] = None,
    init_image: Optional[Path] = None,
    blender_file: Optional[Path] = None,
    blender_script: Optional[Path] = None,
    skip_verifier: bool = False,
) -> Path:
    """调用 VIGA 双 Agent Loop 进行 3D 场景组装。

    实际入口：仓库顶层 `main.py`（不要去调 VIGA-release/main_json.py，
    后者不存在且参数不一致）。

    Args:
        meshes: part_id -> mesh_path 字典
        tree_path: 零件树 JSON 路径
        output_dir: 输出目录（其下会创建 04_assembly/）
        blender_command: Blender 二进制路径
        model: 使用的 VLM
        api_key: LLM API key（默认用 utils/_api_keys.py 里的）
        api_base_url: LLM base_url（默认 dashscope 兼容端点）
        max_rounds: Agent 最大迭代轮数
        target_image: 可选的目标参考图（agent verifier 会用它做视觉对比）
        blender_file: 可选 Blender 模板（默认 data/static_scene/empty_scene.blend）
        blender_script: 可选 Blender 执行脚本（默认 data/static_scene/generator_script.py）
    """
    print("\n" + "=" * 60)
    print("步骤4: VIGA Agent Loop 组装场景")
    print("=" * 60)

    assembly_dir = output_dir / "04_assembly"
    assembly_dir.mkdir(parents=True, exist_ok=True)

    # 1) Blender 二进制
    if blender_command is None:
        if Path(DEFAULT_BLENDER_BINARY).exists():
            blender_command = DEFAULT_BLENDER_BINARY
        else:
            blender_command = "blender"

    # 2) 准备 meshes 目录（GLB 资产）
    meshes_dir = assembly_dir / "meshes"
    meshes_dir.mkdir(exist_ok=True)
    for part_id, mesh_path in meshes.items():
        if mesh_path.exists():
            dest = meshes_dir / f"{part_id}.glb"
            shutil.copy(mesh_path, dest)
            print(f"  Copied: {mesh_path.name} -> {dest}")

    # 3) Blender 模板 + 执行脚本
    if blender_file is None:
        blender_file = VIGA_ROOT / "data" / "static_scene" / "empty_scene.blend"
    if blender_script is None:
        blender_script = VIGA_ROOT / "data" / "static_scene" / "generator_script.py"
    blender_file = Path(blender_file)
    blender_script = Path(blender_script)
    if not blender_file.exists():
        raise FileNotFoundError(f"Blender 模板不存在: {blender_file}")
    if not blender_script.exists():
        raise FileNotFoundError(f"Blender 执行脚本不存在: {blender_script}")

    # 4) Blender save (在 agent loop 过程中持续保存当前 scene state)
    blender_save = assembly_dir / "current_scene.blend"
    blender_save.parent.mkdir(parents=True, exist_ok=True)
    # 初始化为空模板拷贝
    shutil.copy(blender_file, blender_save)

    # 5) 物体描述（target_description = 给 verifier 看的文本描述）
    with tree_path.open("r", encoding="utf-8") as f:
        tree_data = json.load(f)
    object_name = tree_data.get("name", "object")
    target_description = f"一个{object_name}，由以下零件组成："
    for part_id in meshes.keys():
        part_name = part_id
        for part in _collect_parts(tree_data):
            if part.get("part_id") == part_id:
                part_name = part.get("name", part_id)
                break
        target_description += f"\n- {part_name} ({part_id})"
    # 附加完整零件树 JSON 给 agent，方便对照 part_id ↔ name ↔ description
    tree_json_str = json.dumps(tree_data, indent=2, ensure_ascii=False)
    target_description += f"\n\n[Part Tree JSON]\n{tree_json_str}"

    # 6) target_image 准备：agent loop 期望一个目录里含 render1.png 或直接是文件
    #    PromptBuilder._build_system_prompt:82-110 支持 visprompt1/style1/render1.png
    target_dir = assembly_dir / "target"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_render_path: Optional[Path] = None
    if target_image is not None and target_image.exists():
        if target_image.is_dir():
            target_render_path = target_image
        else:
            target_render_path = target_dir / target_image.name
            shutil.copy(target_image, target_render_path)
            # PromptBuilder 优先读 render1.png，重命名使其被识别
            if target_render_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                render1 = target_dir / "render1.png"
                if target_render_path.suffix.lower() != ".png":
                    # 简单转一下扩展名，工具内部按 .png 读
                    pass
                if not render1.exists():
                    shutil.copy(target_render_path, render1)
                target_render_path = target_dir

    # 6b) init_image_path：把 overview 图喂给 agent 当第一轮 reference。
    #     PromptBuilder._build_system_prompt 的 init_image_path 分支 (line 80-91)
    #     会读 <init_image_path>/render1.png 并把它作为 system message 里的 image。
    #     优先使用调用方显式传入的 init_image_path，否则从 02_images/object_overview.png 自动构造。
    init_image_path: Optional[Path] = None
    init_image_explicit = locals().get("init_image", None)  # None if caller didn't pass
    if init_image_explicit is not None and Path(init_image_explicit).exists():
        init_image_path = Path(init_image_explicit)
    else:
        # 自动寻找 overview 图：output_dir/02_images/object_overview.png
        for cand in [
            output_dir / "02_images" / "object_overview.png",
            output_dir / "02_images" / "overview.png",
            output_dir / "object_overview.png",
        ]:
            if cand.exists():
                init_dir = assembly_dir / "init"
                init_dir.mkdir(parents=True, exist_ok=True)
                init_image_path = init_dir
                # PromptBuilder 只在 dir 里没有 render1.png 时才会枚举所有文件，
                # 显式复制一份 render1.png 让它走最直接的路径
                if not (init_dir / "render1.png").exists():
                    shutil.copy(cand, init_dir / "render1.png")
                break

    # 7) LLM 凭证
    key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("QWEN_API_KEY")
    base_url = api_base_url or os.getenv("OPENAI_BASE_URL") or QWEN_BASE_URL
    if not key:
        # 从 _api_keys.py 取
        try:
            from utils._api_keys import QWEN_API_KEY as _qk  # type: ignore
            key = _qk
        except Exception:
            key = None
    if not key:
        raise RuntimeError(
            "未找到 LLM API key。请在 utils/_api_keys.py 中配置 QWEN_API_KEY，"
            "或通过 --api-key 参数传入，或设置环境变量 OPENAI_API_KEY / QWEN_API_KEY。"
        )

    # 8) Generator / Verifier 工具列表
    #    generator-tools: 让 agent 能 initialize_plan → import GLB → execute Blender code
    #    verifier-tools: 让 verifier 能 focus / set_camera / set_visibility / get_scene_info
    generator_tools = ",".join([
        "tools/blender/exec.py",
        "tools/assets/hunyuan3d_assembly.py",
        "tools/generator_base.py",
        "tools/initialize_plan.py",
    ])
    verifier_tools = ",".join([
        "tools/blender/investigator.py",
        "tools/verifier_base.py",
    ])

    # 9) 调用顶层 main.py
    cmd = [
        sys.executable,
        str(VIGA_ROOT / "main.py"),
        "--mode", "static_scene",
        "--model", model,
        "--api-key", key,
        "--api-base-url", base_url,
        "--assets-dir", str(meshes_dir),
        "--output-dir", str(assembly_dir),
        "--blender-command", str(blender_command),
        "--blender-file", str(blender_save),       # 既作为输入模板，又作为持续保存点
        "--blender-script", str(blender_script),
        "--blender-save", str(blender_save),
        "--generator-tools", generator_tools,
        "--verifier-tools", verifier_tools,
        "--init-setting", "minimal",               # 告诉 agent 场景里已经有 GLB 物体
        "--prompt-setting", "init",                # 走 generator_init 的 system prompt
        "--target-description", target_description,
        "--max-rounds", str(max_rounds),
        "--memory-length", "30",
        "--explicit-comp",
        "--num-candidates", "1",
    ]
    if skip_verifier:
        cmd += ["--skip-verifier"]
    if target_render_path is not None:
        cmd += ["--target-image-path", str(target_render_path)]
    if init_image_path is not None:
        cmd += ["--init-image-path", str(init_image_path)]
    # GPU 设备：默认给一块
    if os.getenv("CUDA_VISIBLE_DEVICES") is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    cmd += ["--gpu-devices", os.environ["CUDA_VISIBLE_DEVICES"]]

    print(f"\n场景配置:")
    print(f"  物体: {object_name}")
    print(f"  零件数: {len(meshes)}")
    print(f"  Mesh目录: {meshes_dir}")
    print(f"  Blender: {blender_command}")
    print(f"  Blender file: {blender_save}")
    print(f"  Blender script: {blender_script}")
    print(f"  Target image: {target_render_path}")
    print(f"  LLM: {model} @ {base_url}")
    print(f"\n执行 VIGA Agent Loop ...")
    print(f"命令: {' '.join(cmd)}")

    viga_stdout_file = assembly_dir / "viga_stdout.log"
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(VIGA_ROOT))
    # Write full stdout for debugging
    with open(viga_stdout_file, "w") as f:
        f.write(result.stdout)
        f.write("\n--- STDERR ---\n")
        f.write(result.stderr)
    if result.stderr:
        print("\n--- VIGA stderr ---")
        for line in result.stderr.splitlines()[:30]:
            print(line)
    else:
        print(f"VIGA 执行完成")

    if result.stdout:
        print("\n--- VIGA stdout (tail) ---")
        for line in result.stdout.splitlines()[-80:]:
            print(line)

    # 把当前场景的 blend 复制一个稳定名字（render_glb_preview 用）
    final_blend = assembly_dir / "scene_assembled.blend"
    if blender_save.exists():
        shutil.copy(blender_save, final_blend)
        print(f"Final blend: {final_blend}")

    renders_dir = assembly_dir / "renders"
    if renders_dir.exists():
        render_files = sorted([p for p in renders_dir.rglob("*.png")])
        print(f"\n渲染结果: {len(render_files)} 张图片")
        for rf in render_files[:10]:
            print(f"  - {rf}")

    return assembly_dir


def auto_assemble_parts(
    meshes: Dict[str, Path],
    tree_path: Path,
    output_dir: Path,
    blender_command: Optional[str] = None,
    blender_file: Optional[Path] = None,
    blender_script: Optional[Path] = None,
    target_image: Optional[Path] = None,
) -> Path:
    """Deterministic assembler that places parts in the scene without an LLM agent.

    Strategy:
      * Read the part tree to find which parts are marked as base / middle / top
        (heuristic by name). If no such info exists, sort part_ids by
        lexicographic order.
      * Start from the empty Blender template, then call
        ``import_hunyuan3d_object`` for each part. The tool returns the world
        bbox of the previous part; we stack the next part on top of it
        (z = previous_top_z + small gap) so the assembly is vertical.
      * Finally render the assembled scene from Camera1 and save it as
        ``render1.png`` so it can be inspected just like the agent loop.
    """
    import importlib

    assembly_dir = output_dir / "04_assembly"
    assembly_dir.mkdir(parents=True, exist_ok=True)

    # 1) Copy meshes into the assembly dir
    meshes_dir = assembly_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    for pid, p in meshes.items():
        shutil.copy(p, meshes_dir / p.name)

    # 2) Locate Blender template + script
    blender_file = blender_file or (Path(__file__).resolve().parent.parent / "data" / "static_scene" / "empty_scene.blend")
    blender_script = blender_script or (Path(__file__).resolve().parent.parent / "data" / "static_scene" / "generator_script.py")
    blender_command = blender_command or os.environ.get(
        "BLENDER_COMMAND", "/home/chengyu/Research/Loco_Manipulation/GRAIL/imports/blender/blender")

    # 3) Copy the template to current_scene.blend (will be mutated by h3d tool)
    blender_save = assembly_dir / "current_scene.blend"
    shutil.copy(blender_file, blender_save)

    # 4) Initialise the h3d tool's state
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    h3d = importlib.import_module("tools.assets.hunyuan3d_assembly")
    h3d._state["assets_dir"] = str(meshes_dir)
    h3d._state["blender_file"] = str(blender_save)
    h3d._state["blender_save"] = str(blender_save)
    h3d._state["_scene_cleared"] = False

    # 5) Read part tree to extract names + role hint
    with tree_path.open("r", encoding="utf-8") as f:
        tree_data = json.load(f)
    object_name = tree_data.get("name", "object")
    parts_meta = {p.get("part_id"): p for p in _collect_parts(tree_data) if p.get("part_id")}

    # 6) Decide vertical order: bottom → middle → top
    def _role_hint(pid: str) -> int:
        name = (parts_meta.get(pid, {}) or {}).get("name", pid).lower()
        if any(k in name for k in ["base", "底座", "底", "底盘", "stand", "foundation"]):
            return 0
        if any(k in name for k in ["shade", "lamp", "灯罩", "灯", "top", "head", "帽"]):
            return 2
        return 1  # default middle

    ordered = sorted(meshes.keys(), key=lambda pid: (_role_hint(pid), pid))
    print(f"[auto_assemble] Part order: {ordered}")

    # 7) Import each part, stacking vertically with a small gap
    GAP = 0.05
    for pid in ordered:
        # The tool auto-stacks based on the previous bbox; just pass [0,0,0].
        res = h3d.import_hunyuan3d_object(part_id=pid, location=[0, 0, 0])
        print(f"  [{pid}] -> {res.get('status')}")
        if res.get('status') != 'success':
            print(f"      msg: {res}")

    # 8) Render Camera1 view of the assembled scene
    renders_dir = assembly_dir / "renders" / "auto"
    renders_dir.mkdir(parents=True, exist_ok=True)
    render_script = """
import bpy, os, sys
bpy.context.scene.render.engine = 'CYCLES'
try:
    bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'
    bpy.context.preferences.addons['cycles'].preferences.get_devices()
    for d in bpy.context.preferences.addons['cycles'].preferences.devices:
        if d.type == 'GPU':
            d.use = True
    bpy.context.scene.cycles.device = 'GPU'
except Exception:
    pass
bpy.context.scene.render.resolution_x = 512
bpy.context.scene.render.resolution_y = 512
bpy.context.scene.cycles.samples = 256
out_dir = os.environ.get('OUT_DIR')
bpy.context.scene.camera = next((o for o in bpy.data.objects if o.type == 'CAMERA'), None)
bpy.context.scene.render.filepath = os.path.join(out_dir, 'Camera1.png')
bpy.context.scene.render.image_settings.file_format = 'PNG'
bpy.ops.render.render(write_still=True)
print('[auto_assemble] rendered', bpy.context.scene.render.filepath)
"""
    env = os.environ.copy()
    env["OUT_DIR"] = str(renders_dir)
    cmd = [
        blender_command, "--background", str(blender_save),
        "--python-expr", render_script,
    ]
    print(f"[auto_assemble] Rendering with: {' '.join(cmd[:4])} ...")
    subprocess.run(cmd, env=env, check=False)

    # 9) Finalise blend name
    final_blend = assembly_dir / "scene_assembled.blend"
    shutil.copy(blender_save, final_blend)
    print(f"[auto_assemble] Final blend: {final_blend}")
    return assembly_dir


def _collect_parts(tree_data: Dict) -> List[Dict]:
    """收集所有零件节点"""
    parts = []
    
    def walk(node: Dict):
        if "part_id" in node:
            parts.append(node)
        for child in node.get("parts", []):
            walk(child)
    
    walk(tree_data)
    return parts


# ============== 主流程 ==============

async def run_pipeline(
    description: Optional[str] = None,
    tree_json: Optional[str] = None,
    image_dir: Optional[str] = None,
    mesh_dir: Optional[str] = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    api_key: Optional[str] = None,
    max_gpu: int = MAX_GPU_CONCURRENT,
    skip_tree: bool = False,
    skip_images: bool = False,
    skip_mesh: bool = False,
    skip_assembly: bool = False
) -> PipelineState:
    """运行完整流水线"""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    state = PipelineState(
        description=description or "3D Reconstruction",
        output_dir=output_path
    )
    
    # 保存配置
    config = {
        "description": description,
        "tree_json": tree_json,
        "image_dir": image_dir,
        "output_dir": str(output_dir),
        "max_gpu": max_gpu,
        "timestamp": datetime.now().isoformat()
    }
    
    config_file = output_path / "pipeline_config.json"
    with config_file.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print("\n" + "#"*60)
    print("# VIGA 3D重建流水线")
    print("#"*60)
    print(f"输出目录: {output_path}")
    print(f"最大并发GPU: {max_gpu}")
    print()
    
    try:
        # 步骤1: 生成零件树
        if not skip_tree:
            if tree_json:
                state.tree_json = Path(tree_json)
                print(f"使用已有零件树: {state.tree_json}")
            else:
                state.tree_json = generate_part_tree(description, output_path, api_key)
        else:
            print("跳过零件树生成")
            if tree_json:
                state.tree_json = Path(tree_json)
        
        # 读取树数据
        if state.tree_json:
            with state.tree_json.open("r", encoding="utf-8") as f:
                tree_data = json.load(f)
        else:
            raise ValueError("没有零件树数据")
        
        # 步骤2: 生成零件图
        if not skip_images:
            if image_dir:
                # 使用已有图片
                img_dir = Path(image_dir)
                if img_dir.exists():
                    for img_path in sorted(img_dir.glob("*.png")):
                        part_id = img_path.stem
                        state.part_images[part_id] = img_path
                    print(f"使用已有图片: {len(state.part_images)} 张")
                else:
                    print(f"图片目录不存在: {image_dir}")
                    state.part_images = await generate_part_images(state.tree_json, output_path)
            else:
                state.part_images = await generate_part_images(state.tree_json, output_path)
        else:
            print("跳过图片生成")
            # 即使跳过生成，也尝试从指定目录或默认目录加载
            if image_dir:
                img_dir = Path(image_dir)
                if img_dir.exists():
                    for img_path in sorted(img_dir.glob("*.png")):
                        part_id = img_path.stem
                        state.part_images[part_id] = img_path
                    print(f"从指定目录加载图片: {len(state.part_images)} 张")
            elif state.tree_json:
                default_img_dir = output_path / "02_images"
                if default_img_dir.exists():
                    for img_path in sorted(default_img_dir.glob("*.png")):
                        part_id = img_path.stem
                        state.part_images[part_id] = img_path
                    if state.part_images:
                        print(f"从默认目录加载图片: {len(state.part_images)} 张")
        
        # 步骤3: 生成3D Mesh
        if not skip_mesh:
            if mesh_dir:
                # 使用指定的mesh目录
                mdir = Path(mesh_dir)
                if mdir.exists():
                    for mesh_path in sorted(mdir.glob("*.glb")):
                        part_id = mesh_path.stem
                        state.part_meshes[part_id] = mesh_path
                    print(f"使用已有mesh: {len(state.part_meshes)} 个")
                else:
                    print(f"Mesh目录不存在: {mesh_dir}")
            elif not state.part_images:
                print("没有零件图，跳过mesh生成")
            else:
                state.part_meshes = await generate_3d_meshes(
                    state.part_images,
                    output_path,
                    max_gpu
                )
        else:
            print("跳过mesh生成")
            # 即使跳过生成，也尝试从指定目录或默认目录加载
            if mesh_dir:
                mdir = Path(mesh_dir)
                if mdir.exists():
                    for mesh_path in sorted(mdir.glob("*.glb")):
                        part_id = mesh_path.stem
                        state.part_meshes[part_id] = mesh_path
                    print(f"从指定目录加载mesh: {len(state.part_meshes)} 个")
            elif not state.part_meshes and state.tree_json:
                default_mesh_dir = output_path / "03_meshes"
                if default_mesh_dir.exists():
                    for mesh_path in sorted(default_mesh_dir.glob("*.glb")):
                        part_id = mesh_path.stem
                        state.part_meshes[part_id] = mesh_path
                    if state.part_meshes:
                        print(f"从默认目录加载mesh: {len(state.part_meshes)} 个")
        
        # 步骤4: VIGA组装
        if not skip_assembly:
            if not state.part_meshes:
                print("没有mesh文件，跳过组装")
            else:
                run_viga_assembly(
                    state.part_meshes, 
                    state.tree_json, 
                    output_path,
                    model="qwen-vl-max",
                    api_key=api_key,
                    max_rounds=20
                )
        else:
            print("跳过组装")
        
        # 总结
        print("\n" + "#"*60)
        print("# 流水线完成!")
        print("#"*60)
        print(f"输出目录: {output_path}")
        print(f"零件树: {state.tree_json}")
        print(f"零件图: {len(state.part_images)} 张")
        print(f"Mesh文件: {len(state.part_meshes)} 个")
        print(f"耗时: {state.duration:.1f} 秒")
        
        if state.errors:
            print(f"\n错误记录 ({len(state.errors)}):")
            for err in state.errors:
                print(f"  - {err}")
        
        return state
    
    except Exception as e:
        state.errors.append(str(e))
        print(f"\n流水线出错: {e}")
        import traceback
        traceback.print_exc()
        raise


# ============== 命令行入口 ==============

def main():
    parser = argparse.ArgumentParser(
        description="VIGA 3D重建流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 从描述开始完整流程
  python pipeline/main.py --description "一辆玩具汽车" --output-dir output/toy_car
  
  # 使用已有的零件树
  python pipeline/main.py --tree-json tree.json --image-dir images/ --output-dir output/result
  
  # 跳过某些步骤
  python pipeline/main.py --description "一台风扇" --skip-assembly --output-dir output/fan
  
  # 调整GPU并发数
  python pipeline/main.py --description "一架飞机" --max-gpu 4 --output-dir output/plane
        """
    )
    
    # 输入选项
    input_group = parser.add_argument_group("输入选项")
    input_group.add_argument("--description", "-d", help="要重建的物体描述")
    input_group.add_argument("--tree-json", "-t", help="已有的零件树JSON文件路径")
    input_group.add_argument("--image-dir", "-i", help="已有的零件图目录")
    
    # 输出选项
    output_group = parser.add_argument_group("输出选项")
    output_group.add_argument("--output-dir", "-o", default=DEFAULT_OUTPUT_DIR, help="输出目录")
    output_group.add_argument("--api-key", "-k", help="DeepSeek API Key")
    
    # 流程控制
    flow_group = parser.add_argument_group("流程控制")
    flow_group.add_argument("--max-gpu", type=int, default=MAX_GPU_CONCURRENT, help=f"最大并发GPU数 (默认{MAX_GPU_CONCURRENT})")
    flow_group.add_argument("--skip-tree", action="store_true", help="跳过零件树生成")
    flow_group.add_argument("--skip-images", action="store_true", help="跳过图片生成")
    flow_group.add_argument("--skip-mesh", action="store_true", help="跳过mesh生成")
    flow_group.add_argument("--skip-assembly", action="store_true", help="跳过组装步骤")
    
    args = parser.parse_args()
    
    # 验证参数
    if not args.description and not args.tree_json:
        parser.error("必须提供 --description 或 --tree-json")
    
    # 运行流水线
    asyncio.run(run_pipeline(
        description=args.description,
        tree_json=args.tree_json,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        api_key=args.api_key,
        max_gpu=args.max_gpu,
        skip_tree=args.skip_tree,
        skip_images=args.skip_images,
        skip_mesh=args.skip_mesh,
        skip_assembly=args.skip_assembly
    ))


if __name__ == "__main__":
    main()
