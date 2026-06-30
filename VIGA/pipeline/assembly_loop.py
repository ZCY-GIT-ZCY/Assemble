#!/usr/bin/env python3
"""Run the VIGA agent assembly loop from precomputed tree JSON and overview image."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIGA_ROOT = PROJECT_ROOT
sys.path.insert(0, str(VIGA_ROOT / "VIGA-release"))


def load_part_tree(tree_path: Path) -> str:
    with tree_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return json.dumps(data, ensure_ascii=False, indent=2)


def prepare_assets(output_dir: Path, mesh_dir: Path) -> Path:
    asm_dir = output_dir / "assembly_loop"
    asm_dir.mkdir(parents=True, exist_ok=True)
    dest = asm_dir / "meshes"
    dest.mkdir(exist_ok=True)
    if mesh_dir.exists():
        for p in mesh_dir.glob("*.glb"):
            if p.exists():
                shutil.copy(p, dest / p.name)
    return dest


def _create_empty_blend(blender_command: str, output_path: str) -> None:
    """Create an empty Blender .blend file using headless Blender."""
    cmd = [
        blender_command,
        "--background", "--factory-startup",
        "--python-expr",
        f"import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.wm.save_mainfile(filepath=r'{output_path}')"
    ]
    subprocess.run(cmd, capture_output=True, text=True)


def run() -> None:
    parser = argparse.ArgumentParser(description="Assembly-only agent loop entry")
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tree-json", required=True)
    parser.add_argument("--overview-image", required=True)
    parser.add_argument("--mesh-dir", required=True)
    parser.add_argument("--blender-command", default=os.environ.get("VIGA_BLENDER_PATH", "blender"))
    parser.add_argument("--blender-script", default=str(VIGA_ROOT / "VIGA-release" / "data" / "blendergym" / "assembly_mcp_wrapper.py"))
    parser.add_argument("--model", default="qwen-vl-max")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--api-base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--memory-length", type=int, default=16)
    parser.add_argument("--gpu-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    assets_dir = prepare_assets(output_dir, Path(args.mesh_dir))
    target_description = load_part_tree(Path(args.tree_json))

    # Use absolute paths since main_json.py chdirs into VIGA-release/
    tree_json_abs = str(Path(args.tree_json).resolve())
    overview_image_abs = str(Path(args.overview_image).resolve())
    output_dir_abs = str(output_dir.resolve())
    assets_dir_abs = str(assets_dir.resolve())

    # Pre-create an empty .blend file that Blender can open
    # This is needed because assembly starts from scratch (no init.blend)
    blender_file_abs = str((output_dir / "start.blend").resolve())
    blender_save_abs = str((output_dir / "final.blend").resolve())
    _create_empty_blend(args.blender_command, blender_file_abs)

    cmd = [
        sys.executable,
        str(VIGA_ROOT / "VIGA-release" / "main_json.py"),
        "--mode", "static_scene",
        "--model", args.model,
        "--max-rounds", str(args.max_rounds),
        "--memory-length", str(args.memory_length),
        "--task-name", args.task_name,
        "--target-description", target_description,
        "--output-dir", output_dir_abs,
        "--assets-dir", assets_dir_abs,
        "--generator-tools", "tools/blender/exec.py,tools/assets/hunyuan3d_assembly.py,tools/blender/investigator.py,tools/generator_base.py,tools/initialize_plan.py",
        "--verifier-tools", "tools/verifier_base.py",
        "--prompt-setting", "assembly",
        "--blender-command", args.blender_command,
        "--blender-script", args.blender_script,
        "--blender-file", blender_file_abs,
        "--blender-save", blender_save_abs,
        "--clear-memory",
    ]

    if args.api_key:
        cmd.extend(["--api-key", args.api_key])
    if args.api_base_url:
        cmd.extend(["--api-base-url", args.api_base_url])
    if args.gpu_devices:
        cmd.extend(["--gpu-devices", args.gpu_devices])
    if Path(args.overview_image).exists():
        cmd.extend(["--init-image-path", overview_image_abs])
    if Path(args.tree_json).exists():
        cmd.extend(["--init-code-path", tree_json_abs])

    print(" ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise SystemExit(1)
    print(result.stdout[-4000:] if result.stdout else "")


if __name__ == "__main__":
    run()
