"""Assembly runner that drives the existing VIGA agent loop with precomputed design inputs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIGA_ROOT = PROJECT_ROOT
sys.path.insert(0, str(VIGA_ROOT / "VIGA-release"))


def _read_text(path: Optional[Path]) -> str:
    if not path:
        return ""
    path = Path(path)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def run_assembly_loop(
    task_name: str,
    output_dir: Path,
    tree_json: Optional[Path],
    overview_image: Optional[Path],
    assets_dir: Optional[Path],
    blender_command: str,
    model: str,
    api_key: Optional[str],
    api_base_url: Optional[str],
    max_rounds: int,
    memory_length: int,
    gpu_devices: Optional[str],
) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)

    target_description_parts = []
    tree_text = _read_text(tree_json)
    if tree_text:
        target_description_parts.append(tree_text.strip())

    target_description = "\n\n".join(target_description_parts).strip() or task_name

    cmd = [
        sys.executable,
        str(VIGA_ROOT / "VIGA-release" / "main_json.py"),
        "--mode", "static_scene",
        "--model", model,
        "--max-rounds", str(max_rounds),
        "--memory-length", str(memory_length),
        "--task-name", task_name,
        "--target-description", target_description,
        "--output-dir", str(output_dir),
        "--generator-tools", "tools/blender/exec.py,tools/assets/hunyuan3d_assembly.py,tools/blender/investigator.py,tools/generator_base.py,tools/initialize_plan.py",
        "--verifier-tools", "tools/verifier_base.py",
        "--prompt-setting", "assembly",
        "--blender-command", blender_command,
        "--blender-script", "data/blendergym/pipeline_render_script.py",
        "--clear-memory",
    ]

    if api_key:
        cmd.extend(["--api-key", api_key])
    if api_base_url:
        cmd.extend(["--api-base-url", api_base_url])
    if gpu_devices:
        cmd.extend(["--gpu-devices", gpu_devices])
    if tree_json:
        cmd.extend(["--init-code-path", str(tree_json)])
    if overview_image:
        cmd.extend(["--init-image-path", str(overview_image)])
    if assets_dir:
        cmd.extend(["--assets-dir", str(assets_dir)])

    print(" ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        return False
    print(result.stdout[-4000:] if result.stdout else "")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VIGA assembly loop from design JSON and overview image")
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tree-json")
    parser.add_argument("--overview-image")
    parser.add_argument("--assets-dir")
    parser.add_argument("--blender-command", default=os.environ.get("VIGA_BLENDER_PATH", "blender"))
    parser.add_argument("--model", default="qwen-vl-max")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--api-base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--memory-length", type=int, default=16)
    parser.add_argument("--gpu-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES"))
    args = parser.parse_args()

    ok = run_assembly_loop(
        task_name=args.task_name,
        output_dir=Path(args.output_dir),
        tree_json=Path(args.tree_json) if args.tree_json else None,
        overview_image=Path(args.overview_image) if args.overview_image else None,
        assets_dir=Path(args.assets_dir) if args.assets_dir else None,
        blender_command=args.blender_command,
        model=args.model,
        api_key=args.api_key,
        api_base_url=args.api_base_url,
        max_rounds=args.max_rounds,
        memory_length=args.memory_length,
        gpu_devices=args.gpu_devices,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
