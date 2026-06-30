"""End-to-end driver for the VIGA Agent Loop on top of pre-generated meshes.

Usage:
    python pipeline/run_agent_loop.py --output-dir output/test_pipeline_check

Skips steps 1-3 (tree / images / meshes already exist) and goes straight to
step 4 (VIGA agent loop) using pipeline.main.run_viga_assembly.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

VIGA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VIGA / "pipeline"))
sys.path.insert(0, str(VIGA))

from pipeline.main import run_viga_assembly, auto_assemble_parts  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument("--max-rounds", "-r", type=int, default=2)
    p.add_argument("--model", default="qwen-vl-max")
    p.add_argument("--target-image", default=None,
                   help="Path to a reference image (default: 02_images/object_overview.png)")
    p.add_argument("--agent-mode", default="auto", choices=["auto", "llm"],
                   help="auto = deterministic auto-assemble without an LLM agent; "
                        "llm = run the dual-agent generator/verifier loop.")
    p.add_argument("--skip-verifier", dest="skip_verifier", action="store_true",
                   help="Skip the Verifier agent: feed the generator's last "
                        "render image back as the next round's user message.")
    args = p.parse_args()

    output_dir = Path(args.output_dir).resolve()
    tree_path = output_dir / "01_tree" / "part_tree.json"
    mesh_dir = output_dir / "03_meshes"
    if not tree_path.exists():
        raise SystemExit(f"Missing part tree: {tree_path}")
    if not mesh_dir.exists():
        raise SystemExit(f"Missing mesh dir: {mesh_dir}")

    meshes = {p.stem: p for p in sorted(mesh_dir.glob("*.glb"))}
    if not meshes:
        raise SystemExit(f"No GLBs in {mesh_dir}")

    target_image = None
    if args.target_image:
        target_image = Path(args.target_image).resolve()
    else:
        cand = output_dir / "02_images" / "object_overview.png"
        if cand.exists():
            target_image = cand

    print(f"[driver] output-dir: {output_dir}")
    print(f"[driver] tree: {tree_path}")
    print(f"[driver] meshes: {len(meshes)}")
    for k, v in meshes.items():
        print(f"           {k}: {v}")
    print(f"[driver] target image: {target_image}")
    print(f"[driver] agent mode: {args.agent_mode}")
    if args.agent_mode == "llm":
        print(f"[driver] max rounds: {args.max_rounds}, model: {args.model}")
    else:
        print(f"[driver] using deterministic auto-assemble")

    if args.agent_mode == "auto":
        assembly_dir = auto_assemble_parts(
            meshes=meshes,
            tree_path=tree_path,
            output_dir=output_dir,
            target_image=target_image,
        )
    else:
        assembly_dir = run_viga_assembly(
            meshes=meshes,
            tree_path=tree_path,
            output_dir=output_dir,
            model=args.model,
            max_rounds=args.max_rounds,
            target_image=target_image,
            skip_verifier=args.skip_verifier,
        )
    print(f"[driver] Done. assembly_dir = {assembly_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())