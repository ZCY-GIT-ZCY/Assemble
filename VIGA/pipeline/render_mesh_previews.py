#!/usr/bin/env python3
"""Render per-mesh 9-view previews and assemble a single collage.

Standalone entry for the "step 4.5" pipeline stage. Takes a directory of
canonical GLB meshes (typically ``<output>/03_meshes``) and produces:

    <output>/03_mesh_previews/<stem>/
        view_01.png ... view_09.png   # 9-angle renders
        collage.png                   # 9 views stitched side-by-side
    <output>/03_mesh_previews/meshes_collage.png   # all meshes in one row

This is what the VIGA agent loop sees as its target image, so that it can
reason about the real geometry of each part instead of a hand-drawn
overview.

Usage:
    python pipeline/render_mesh_previews.py \
        --mesh-dir output/test_chair/03_meshes \
        --output-dir output/test_chair

    # Override resolution / angles / engine
    python pipeline/render_mesh_previews.py \
        --mesh-dir output/test_chair/03_meshes \
        --output-dir output/test_chair \
        --angles 9 --size 512 --engine BLENDER_EEVEE_NEXT
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``pipeline`` importable so we can reuse step_preview_meshes from
# ``run_e2e.py``. Adding VIGA_ROOT to sys.path also lets us import the
# tool module with its real name.
PIPELINE_DIR = Path(__file__).resolve().parent
VIGA_ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(VIGA_ROOT))

# Re-use the canonical helper from the orchestrator so this entry stays in
# sync with the e2e pipeline.
from run_e2e import step_preview_meshes, DEFAULT_BLENDER  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render 9-angle previews of every canonical mesh and "
                    "build a single collage image for the agent loop.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mesh-dir", "-m", required=True,
                        help="Directory containing canonical .glb meshes "
                             "(e.g. output/<name>/03_meshes).")
    parser.add_argument("--output-dir", "-o", required=True,
                        help="Pipeline output dir. Previews are written to "
                             "<output-dir>/03_mesh_previews/.")
    parser.add_argument("--angles", type=int, default=9,
                        help="Number of camera angles per mesh (default: 9).")
    parser.add_argument("--size", type=int, default=512,
                        help="Per-view render size in pixels (default: 512).")
    parser.add_argument("--engine", default="BLENDER_EEVEE_NEXT",
                        choices=["BLENDER_EEVEE_NEXT", "CYCLES"],
                        help="Blender render engine (default: BLENDER_EEVEE_NEXT).")
    parser.add_argument("--blender", default=DEFAULT_BLENDER,
                        help="Path to the Blender executable.")
    parser.add_argument("--force", action="store_true",
                        help="Re-render every mesh even if a fresh collage "
                             "already exists.")
    args = parser.parse_args()

    mesh_dir = Path(args.mesh_dir).resolve()
    out_dir = Path(args.output_dir).resolve()

    if not mesh_dir.exists():
        raise SystemExit(f"Mesh dir not found: {mesh_dir}")
    if not any(mesh_dir.glob("*.glb")):
        raise SystemExit(f"No .glb meshes in {mesh_dir}")

    print("=" * 60)
    print("VIGA Mesh Preview Renderer (step 4.5)")
    print("=" * 60)
    print(f"Mesh dir   : {mesh_dir}")
    print(f"Output dir : {out_dir / '03_mesh_previews'}")
    print(f"Angles     : {args.angles}")
    print(f"Size       : {args.size}x{args.size}")
    print(f"Engine     : {args.engine}")
    print(f"Blender    : {args.blender}")
    print("=" * 60)

    preview_dir = step_preview_meshes(
        mesh_dir=mesh_dir,
        out_dir=out_dir,
        angles=args.angles,
        size=args.size,
        engine=args.engine,
        blender_path=args.blender,
        skip=False,  # CLI always runs
    )

    collage = preview_dir / "meshes_collage.png"
    print()
    if collage.exists():
        print(f"Collage    : {collage}")
    else:
        print("[WARN] meshes_collage.png was not produced "
              "(check Pillow availability / per-mesh renders above)")
        return 1

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())