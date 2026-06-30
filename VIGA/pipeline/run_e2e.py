#!/usr/bin/env python3
"""VIGA End-to-End Pipeline Orchestrator.

Runs the full VIGA 3D-asset pipeline in one command:

  1. Tree design            (VIGA/text-to-image/GetTree.py)
  2. Part-image generation  (VIGA/text-to-image/GetImage.py)
  3. Mesh generation        (Hunyuan3D-2.1, via pipeline.hunyuan3d_wrapper)
  4. Mesh filtering         (VIGA/tools/remove_planar_artifacts_v8.py)
  4.5 Mesh previews         (VIGA/tools/render_glb_preview.py, per-mesh 9-view collage)
  5. Agent-loop assembly    (VIGA/pipeline/run_agent_loop.py)
  6. Multi-view rendering   (VIGA/tools/render_glb_preview.py)

Each step is also independently runnable (via --skip-* flags or by calling
each underlying script directly). The orchestrator reports timing, errors,
and final outputs.

Usage:
  python pipeline/run_e2e.py --description "一个台灯" -o output/test_lamp
  python pipeline/run_e2e.py --description "an office chair" \\
      -o output/chair --max-gpu 4 --model qwen-vl-max --max-rounds 8

If the image-gen API is down, you can pass --reference-image to use an
external overview and skip the GetTree + overview-generation step.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# --- Path bootstrap so we can import VIGA modules -----------------------
PIPELINE_DIR = Path(__file__).resolve().parent
VIGA_ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(VIGA_ROOT))

PROJECT_ROOT = VIGA_ROOT.parent  # 3D_Model_Generating/

DEFAULT_API_KEY = "sk-2eb0ae881684429386ff6868bd39cf65"  # DeepSeek (Step 1 GetTree only)
DEFAULT_BLENDER = "/home/chengyu/Research/Loco_Manipulation/GRAIL/imports/blender/blender"
DEFAULT_MODEL = "qwen-vl-max"


# ============================================================
#  Small utilities
# ============================================================
def log_step(step: int, title: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}\n[Step {step}] {title}\n{bar}", flush=True)


def run_subprocess(cmd: List[str], desc: str, cwd: Optional[Path] = None) -> int:
    print(f"[{desc}] $ {' '.join(str(c) for c in cmd[:6])}{' ...' if len(cmd) > 6 else ''}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if proc.returncode != 0:
        print(f"[{desc}] FAILED with exit code {proc.returncode}", flush=True)
    return proc.returncode


def collect_leaves(tree: Dict) -> List[Dict]:
    """Walk a part-tree JSON and return every leaf node in order."""
    leaves: List[Dict] = []

    def walk(node: Dict) -> None:
        kids = node.get("parts") or node.get("children") or []
        if kids:
            for p in kids:
                walk(p)
        else:
            leaves.append(node)

    walk(tree)
    return leaves


# ============================================================
#  Step 1: Tree design
# ============================================================
def step_get_tree(description: str, out_dir: Path, api_key: Optional[str],
                   tree_path: Optional[Path]) -> Path:
    log_step(1, "Tree design (GetTree.py)")
    target = tree_path or (out_dir / "01_tree" / "part_tree.json")
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists():
        print(f"[Step1] Reusing existing tree: {target}", flush=True)
        return target

    cmd = [
        sys.executable,
        str(VIGA_ROOT / "text-to-image" / "GetTree.py"),
        "--description", description,
        "--output", str(target),
    ]
    if api_key:
        cmd.extend(["--api-key", api_key])

    rc = run_subprocess(cmd, "Step1: GetTree")
    if rc != 0 or not target.exists():
        raise SystemExit(f"Step1 failed; tree not found at {target}")
    return target


# ============================================================
#  Step 2: Part images
# ============================================================
def step_get_images(tree_path: Path, image_dir: Path, api_key: Optional[str],
                    reference_image: Optional[Path], skip_overview: bool) -> Path:
    log_step(2, "Part-image generation (GetImage.py)")
    image_dir.mkdir(parents=True, exist_ok=True)

    # Already generated?
    existing = sorted(image_dir.glob("[0-9]*.png"))
    if existing:
        print(f"[Step2] Reusing {len(existing)} existing images in {image_dir}", flush=True)
        return image_dir

    cmd = [
        sys.executable,
        str(VIGA_ROOT / "text-to-image" / "GetImage.py"),
        "--json", str(tree_path),
        "--output-dir", str(image_dir),
        "--size", "1:1",
    ]
    if skip_overview:
        cmd.append("--no-overview")
    if reference_image:
        cmd.extend(["--reference-image", str(reference_image)])

    rc = run_subprocess(cmd, "Step2: GetImage")
    if rc != 0:
        raise SystemExit("Step2 failed")
    return image_dir


# ============================================================
#  Step 3: Mesh generation (Hunyuan3D)
# ============================================================
async def step_meshes(image_dir: Path, mesh_dir: Path, max_gpu: int) -> Path:
    log_step(3, "Mesh generation (Hunyuan3D)")
    mesh_dir.mkdir(parents=True, exist_ok=True)

    # Skip if all leaf parts already have a .glb
    with open(image_dir.parent / "01_tree" / "part_tree.json") as f:
        tree = json.load(f)
    leaves = collect_leaves(tree)
    expected = {leaf["part_id"] for leaf in leaves}
    existing = {p.stem for p in mesh_dir.glob("*.glb")}
    missing = expected - existing
    if not missing:
        print(f"[Step3] Reusing {len(existing)} existing meshes in {mesh_dir}", flush=True)
        return mesh_dir
    if existing:
        print(f"[Step3] Will regenerate missing parts: {sorted(missing)}", flush=True)

    # Build image_dict from existing part PNGs (only the missing parts).
    images: Dict[str, str] = {}
    for leaf in leaves:
        pid = leaf["part_id"]
        if pid in existing:
            continue  # keep existing mesh
        img = image_dir / f"{pid}.png"
        if not img.exists():
            # Fall back to any PNG whose stem matches
            cand = sorted(image_dir.glob(f"{pid}*.png"))
            if not cand:
                raise SystemExit(f"[Step3] No image found for part {pid} in {image_dir}")
            img = cand[0]
        images[pid] = str(img)

    if not images:
        return mesh_dir

    from gpu_scheduler import GPUScheduler
    from hunyuan3d_wrapper import Hunyuan3DWrapper

    scheduler = GPUScheduler(max_concurrent=max_gpu)
    wrapper = Hunyuan3DWrapper(output_dir=mesh_dir, scheduler=scheduler)
    results = await wrapper.generate_batch(images)

    ok, fail = 0, 0
    for pid, res in results.items():
        if res.status == "success" and res.mesh_path:
            print(f"  [OK]   {pid} -> {res.mesh_path}", flush=True)
            ok += 1
        else:
            print(f"  [FAIL] {pid}: {res.error}", flush=True)
            fail += 1
    print(f"[Step3] {ok}/{ok + fail} meshes generated", flush=True)
    if fail and not existing:
        raise SystemExit(f"[Step3] All mesh generations failed")
    return mesh_dir


# ============================================================
#  Step 3.5: Overview mesh (Hunyuan3D on object_overview.png)
# ============================================================
async def step_overview_mesh(image_dir: Path, raw_mesh_dir: Path,
                             max_gpu: int) -> Optional[Path]:
    """Generate a Hunyuan3D mesh for the overall object_overview.png.

    The overview mesh is a *separate* asset used only for downstream
    visualization (9-view preview rendered next to per-part previews, and
    optionally copied alongside the final assembly for side-by-side
    comparison). It is NOT used as a part by the agent loop, and is filtered
    out of every step that iterates canonical parts.
    """
    overview_img = image_dir / "object_overview.png"
    if not overview_img.exists():
        print("[Step3.5] no object_overview.png; skipping overview mesh",
              flush=True)
        return None

    log_step("3.5", "Overview mesh (Hunyuan3D on object_overview.png)")
    raw_mesh_dir.mkdir(parents=True, exist_ok=True)
    overview_glb = raw_mesh_dir / "object_overview.glb"

    if overview_glb.exists() and overview_glb.stat().st_size > 0:
        print(f"[Step3.5] reusing existing {overview_glb}", flush=True)
        return overview_glb

    from gpu_scheduler import GPUScheduler
    from hunyuan3d_wrapper import Hunyuan3DWrapper

    scheduler = GPUScheduler(max_concurrent=max_gpu)
    wrapper = Hunyuan3DWrapper(output_dir=raw_mesh_dir, scheduler=scheduler)
    results = await wrapper.generate_batch({"object_overview": str(overview_img)})
    res = results.get("object_overview")
    if res and res.status == "success" and res.mesh_path:
        print(f"[Step3.5] overview mesh -> {res.mesh_path}", flush=True)
        return Path(res.mesh_path)
    err = res.error if res else "no result"
    print(f"[Step3.5] overview mesh generation failed: {err}", flush=True)
    return None


# ============================================================
#  Step 4: Mesh filtering (remove planar artifacts)
# ============================================================
def step_filter(raw_mesh_dir: Path, clean_mesh_dir: Path) -> Path:
    log_step(4, "Mesh filtering (remove_planar_artifacts_v8.py)")
    clean_mesh_dir.mkdir(parents=True, exist_ok=True)

    script = VIGA_ROOT / "tools" / "remove_planar_artifacts_v8.py"

    # Only process canonical meshes (drop "_direct", "_f", "_fixed",
    # "_fixed2", "_report.json" and "object_overview.glb" which are not
    # real parts).
    canonical = [g for g in sorted(raw_mesh_dir.glob("*.glb"))
                 if "_" not in g.stem and g.stem != "object_overview"]
    if not canonical:
        # Fall back to whatever .glb we have.
        canonical = sorted(raw_mesh_dir.glob("*.glb"))

    n_done = 0
    n_skipped = 0
    for raw in canonical:
        out = clean_mesh_dir / raw.name
        if out.exists() and out.stat().st_mtime > raw.stat().st_mtime:
            print(f"  [SKIP] {raw.name} (clean version newer)", flush=True)
            n_skipped += 1
            continue
        report_json = clean_mesh_dir / f"{raw.stem}.report.json"
        cmd = [
            sys.executable,
            str(script),
            str(raw),
            str(out),
            "--report-json", str(report_json),
        ]
        rc = run_subprocess(cmd, f"Step4: filter {raw.name}")
        if rc == 0 and out.exists():
            n_done += 1
        else:
            # Fall back: copy raw mesh so later steps can still run
            print(f"  [WARN] filter failed for {raw.name}; copying raw mesh", flush=True)
            shutil.copy(raw, out)
            n_done += 1
    print(f"[Step4] {n_done} filtered, {n_skipped} reused (canonical={len(canonical)})", flush=True)
    return clean_mesh_dir


# ============================================================
#  Step 3.6: Overview-mesh 9-view preview
# ============================================================
def step_overview_preview(raw_mesh_dir: Path, out_dir: Path,
                          angles: int, size: int,
                          engine: str, blender_path: str) -> Optional[Path]:
    """Render the overview mesh from 9 fixed-pose cameras.

    Output goes to ``03_mesh_previews/object_overview/collage.png`` plus
    the individual ``view_*.png`` files (with --keep-views). This sits
    alongside the per-part previews so reviewers can compare the original
    overview image against the actual generated mesh, and against each
    part mesh in isolation.
    """
    overview_glb = raw_mesh_dir / "object_overview.glb"
    if not overview_glb.exists() or overview_glb.stat().st_size == 0:
        print("[Step3.6] no overview mesh; skipping 9-view preview",
              flush=True)
        return None

    log_step("3.6", "Overview-mesh 9-view preview (render_glb_preview.py)")

    preview_dir = out_dir / "03_mesh_previews" / "object_overview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    collage = preview_dir / "collage.png"
    views_dir = preview_dir / "views"

    if collage.exists() and collage.stat().st_mtime > overview_glb.stat().st_mtime:
        print(f"[Step3.6] reusing existing {collage}", flush=True)
        return preview_dir

    # Use the same temp-collage trick as step 4.5 so render_glb_preview.py
    # can leave its tool-side temp dir behind, and so --keep-views emits
    # per-view PNGs that we then move into preview_dir/views/.
    tmp_collage = preview_dir / "_collage_tmp.png"
    if tmp_collage.exists():
        tmp_collage.unlink()
    for stale in preview_dir.glob(".temp_*"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)

    cmd = [
        sys.executable,
        str(VIGA_ROOT / "tools" / "render_glb_preview.py"),
        str(overview_glb),
        str(tmp_collage),
        "--angles", str(angles),
        "--size", str(size),
        "--engine", engine,
        "--blender", blender_path,
        "--keep-views",
    ]
    rc = run_subprocess(cmd, "Step3.6: overview preview")
    if rc != 0 or not tmp_collage.exists():
        print(f"[Step3.6] preview render failed; cleaning partial outputs",
              flush=True)
        for stale in [collage, tmp_collage]:
            if stale.exists():
                stale.unlink()
        return None

    # Move tool-side temp dir into preview_dir/views/ for tidiness.
    if views_dir.exists():
        shutil.rmtree(views_dir)
    for tool_views in preview_dir.glob(".temp_*"):
        if tool_views.is_dir():
            tool_views.rename(views_dir)
            break
    tmp_collage.rename(collage)
    print(f"[Step3.6] overview preview -> {collage}", flush=True)
    return preview_dir


# ============================================================
#  Step 4.5: Render per-mesh previews (9-angle collage per mesh)
# ============================================================
def step_preview_meshes(mesh_dir: Path, out_dir: Path,
                        angles: int, size: int,
                        engine: str, blender_path: str,
                        skip: bool = False) -> Path:
    preview_dir = out_dir / "03_mesh_previews"
    if skip:
        if preview_dir.exists():
            print(f"[Step4.5] skipped; using existing {preview_dir}", flush=True)
        else:
            print("[Step4.5] skipped; preview_dir does not exist yet", flush=True)
        return preview_dir

    log_step(4.5, "Mesh preview rendering (per-mesh 9-view collage)")

    canonical = [g for g in sorted(mesh_dir.glob("*.glb"))
                 if "_" not in g.stem and g.stem != "object_overview"]
    if not canonical:
        canonical = sorted(mesh_dir.glob("*.glb"))

    preview_dir.mkdir(parents=True, exist_ok=True)
    n_done = 0
    n_skipped = 0

    for glb in canonical:
        mesh_out = preview_dir / glb.stem
        collage = mesh_out / "collage.png"
        # Only re-render if the collage is missing or older than the mesh
        if collage.exists() and collage.stat().st_mtime > glb.stat().st_mtime:
            print(f"  [SKIP] {glb.name} (collage newer)", flush=True)
            n_skipped += 1
            continue

        # render_glb_preview.py treats ``output`` as the final collage PNG
        # path and derives its temp view dir from that. We point it at a
        # temp file inside mesh_out so the tool can freely create
        # .temp_collage/ next to it; afterwards we keep the per-view PNGs
        # in mesh_out for downstream inspection.
        mesh_out.mkdir(exist_ok=True)
        tmp_collage = mesh_out / "_collage_tmp.png"
        if tmp_collage.exists():
            tmp_collage.unlink()
        # Wipe any stale temp dirs from previous runs so the tool starts clean.
        for stale in mesh_out.glob(".temp_*"):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)

        cmd = [
            sys.executable,
            str(VIGA_ROOT / "tools" / "render_glb_preview.py"),
            str(glb),
            str(tmp_collage),
            "--angles", str(angles),
            "--size", str(size),
            "--engine", engine,
            "--blender", blender_path,
            "--keep-views",
        ]
        rc = run_subprocess(cmd, f"Step4.5: preview {glb.name}")

        if rc == 0 and tmp_collage.exists():
            # Move any tool-side temp dirs left behind (e.g. .temp_collage/)
            # into mesh_out/views/ for tidiness. The tool's temp dir name is
            # derived from the output file's stem, so we glob to find it.
            for tool_views in mesh_out.glob(".temp_*"):
                if not tool_views.is_dir():
                    continue
                final_views = mesh_out / "views"
                if final_views.exists():
                    shutil.rmtree(final_views)
                tool_views.rename(final_views)
                break  # there should only ever be one temp dir
            # Rename _collage_tmp.png -> collage.png
            tmp_collage.rename(collage)
            n_done += 1
        else:
            print(f"  [WARN] preview render failed for {glb.name}", flush=True)
            # Clean up partial outputs so retries don't see a stale collage.
            for stale in [collage, tmp_collage]:
                if stale.exists():
                    stale.unlink()

    print(f"[Step4.5] {n_done} rendered, {n_skipped} reused", flush=True)

    # Assemble per-mesh collage as the single reference image for the agent loop
    mesh_collage = preview_dir / "meshes_collage.png"
    _make_mesh_preview_collage(preview_dir, mesh_collage, image_size=size)

    return preview_dir


def _make_mesh_preview_collage(preview_dir: Path, output_path: Path,
                               image_size: int = 512) -> None:
    """Assemble per-mesh view_* PNGs into a single side-by-side collage PNG."""
    try:
        from PIL import Image
    except ImportError:
        print("  [WARN] Pillow not available; skipping collage", flush=True)
        return

    rows = []
    for mesh_folder in sorted(preview_dir.iterdir()):
        if not mesh_folder.is_dir():
            continue
        # Per-mesh views may live directly under mesh_folder or under
        # mesh_folder/views/ (the layout step 4.5 leaves behind).
        view_candidates = [
            mesh_folder / "views",
            mesh_folder,
        ]
        views = []
        for d in view_candidates:
            if d.is_dir():
                views = sorted(d.glob("view_*.png"))
                if views:
                    break
        if not views:
            continue
        row_imgs = [Image.open(v).convert("RGB") for v in views]
        row = Image.new("RGB", (len(row_imgs) * image_size, image_size))
        for i, img in enumerate(row_imgs):
            row.paste(img.resize((image_size, image_size)), (i * image_size, 0))
        rows.append(row)

    if not rows:
        print("  [WARN] no views found for collage", flush=True)
        return

    collage = Image.new("RGB", (max(r.width for r in rows), len(rows) * image_size))
    for y, img in enumerate(rows):
        collage.paste(img, (0, y * image_size))
    collage.save(output_path)


# ============================================================
#  Step 5: Agent-loop assembly
# ============================================================
def step_agent_loop(clean_mesh_dir: Path, out_dir: Path, model: str,
                     max_rounds: int, target_image: Optional[Path],
                     agent_mode: str, skip_verifier: bool = False) -> Path:
    log_step(5, "Agent-loop assembly (run_agent_loop.py)")

    # Stage meshes where run_agent_loop expects them. Only include canonical
    # part meshes (drop helper variants like "_direct", "_fixed").
    asm_mesh_dir = out_dir / "04_assembly" / "meshes"
    asm_mesh_dir.mkdir(parents=True, exist_ok=True)
    canonical = [g for g in sorted(clean_mesh_dir.glob("*.glb"))
                 if "_" not in g.stem and g.stem != "object_overview"]
    if not canonical:
        canonical = sorted(clean_mesh_dir.glob("*.glb"))
    for g in canonical:
        dst = asm_mesh_dir / g.name
        if not dst.exists():
            shutil.copy(g, dst)

    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "run_agent_loop.py"),
        "--output-dir", str(out_dir),
        "--max-rounds", str(max_rounds),
        "--model", model,
        "--agent-mode", agent_mode,
    ]
    if skip_verifier:
        cmd.append("--skip-verifier")
    if target_image:
        cmd.extend(["--target-image", str(target_image)])

    rc = run_subprocess(cmd, "Step5: agent_loop")
    if rc != 0:
        raise SystemExit("Step5 failed")
    return out_dir / "04_assembly"


# ============================================================
#  Step 6: Multi-view render
# ============================================================
def step_render(assembly_dir: Path, out_dir: Path, angles: int, size: int,
                engine: str, blender_path: str) -> Path:
    log_step(6, "Multi-view render (render_glb_preview.py)")

    final_blend = assembly_dir / "scene_assembled.blend"
    if not final_blend.exists():
        raise SystemExit(f"[Step6] scene_assembled.blend not found at {final_blend}")

    # Render preview reads a GLB, but we have a .blend with everything already
    # composed. We export the blend's objects to a temporary GLB so render_glb_preview
    # can run unchanged.
    preview_glb = assembly_dir / "assembled.glb"
    _export_blend_to_glb(final_blend, preview_glb, blender_path)

    render_png = out_dir / "06_preview" / "final_render.png"
    cmd = [
        sys.executable,
        str(VIGA_ROOT / "tools" / "render_glb_preview.py"),
        str(preview_glb),
        str(render_png),
        "--angles", str(angles),
        "--size", str(size),
        "--engine", engine,
        "--blender", blender_path,
    ]
    rc = run_subprocess(cmd, "Step6: render_preview")
    if rc != 0 or not render_png.exists():
        raise SystemExit("Step6 failed")
    return render_png


def _export_blend_to_glb(blend_path: Path, glb_path: Path, blender_path: str) -> None:
    """Use Blender in --background mode to export a .blend file as a single GLB."""
    if glb_path.exists():
        return
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    script = f"""
import bpy
bpy.ops.wm.open_mainfile(filepath=r'{blend_path}')
# Keep only the actual meshes (drop Camera/Sun/Empty if present) to avoid
# exporting weird hierarchies to GLB.
bpy.ops.object.select_all(action='DESELECT')
for o in list(bpy.data.objects):
    if o.type == 'MESH':
        o.select_set(True)
bpy.ops.export_scene.gltf(filepath=r'{glb_path}', use_selection=True)
print('EXPORT_DONE')
"""
    tmp = blend_path.parent / "_export_to_glb.py"
    tmp.write_text(script)
    try:
        cmd = [blender_path, "--background", "--python", str(tmp)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0 or not glb_path.exists():
            print("[Step6] GLB export failed:\n" + (result.stderr or "")[-500:], flush=True)
            raise SystemExit("Step6 GLB export failed")
    finally:
        if tmp.exists():
            tmp.unlink()


# ============================================================
#  Main entry point
# ============================================================
async def main_async() -> int:
    parser = argparse.ArgumentParser(
        description="VIGA end-to-end pipeline orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-d", "--description", required=True,
                        help="Text description of the target object.")
    parser.add_argument("-o", "--output-dir", required=True,
                        help="Pipeline output directory (e.g. output/lamp).")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY,
                        help="API key for image/tree generation.")
    parser.add_argument("--reference-image", default=None,
                        help="External overview PNG; skips GetTree + overview generation.")
    parser.add_argument("--max-gpu", type=int, default=7,
                        help="Max concurrent Hunyuan3D GPU jobs.")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="LLM model for the agent loop (default: qwen-vl-max).")
    parser.add_argument("--max-rounds", type=int, default=8,
                        help="Max agent-loop rounds.")
    parser.add_argument("--agent-mode", default="llm", choices=["llm", "auto"],
                        help="llm = generator/verifier loop; auto = deterministic.")
    parser.add_argument("--skip-verifier", dest="skip_verifier", action="store_true",
                        help="Skip the Verifier agent: feed the generator's last render image back "
                             "as the next round's user message (faster, works around verifier issues).")
    parser.add_argument("--render-angles", type=int, default=9,
                        help="Number of angles for the final preview render.")
    parser.add_argument("--render-size", type=int, default=512,
                        help="Resolution per view for the final preview render.")
    parser.add_argument("--render-engine", default="BLENDER_EEVEE_NEXT",
                        choices=["BLENDER_EEVEE_NEXT", "CYCLES"],
                        help="Blender render engine.")
    parser.add_argument("--blender", default=DEFAULT_BLENDER,
                        help="Path to the Blender executable.")
    parser.add_argument("--no-overview", action="store_true",
                        help="Skip overview image generation even without --reference-image.")
    # Skip flags (start at 0 to align with visible "Step N" labels)
    parser.add_argument("--skip-tree", dest="skip_tree", action="store_true")
    parser.add_argument("--skip-images", dest="skip_images", action="store_true")
    parser.add_argument("--skip-meshes", dest="skip_meshes", action="store_true")
    parser.add_argument("--skip-overview-mesh", dest="skip_overview_mesh",
                        action="store_true",
                        help="Skip step 3.5 (Hunyuan3D on object_overview.png).")
    parser.add_argument("--skip-overview-preview", dest="skip_overview_preview",
                        action="store_true",
                        help="Skip step 3.6 (9-view preview of overview mesh).")
    parser.add_argument("--skip-filter", dest="skip_filter", action="store_true")
    parser.add_argument("--skip-preview", dest="skip_preview", action="store_true",
                        help="Skip step 4.5 (per-mesh preview rendering).")
    parser.add_argument("--skip-assembly", dest="skip_assembly", action="store_true")
    parser.add_argument("--skip-render", dest="skip_render", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # If user passed an external overview, skip step 1 entirely.
    if args.reference_image:
        args.no_overview = True
        args.skip_tree = True

    print("=" * 60)
    print("VIGA End-to-End Pipeline")
    print("=" * 60)
    print(f"Description : {args.description}")
    print(f"Output dir  : {out_dir}")
    if args.reference_image:
        print(f"Reference   : {args.reference_image}")
    print(f"Model       : {args.model}  Agent rounds: {args.max_rounds}  GPUs: {args.max_gpu}")
    print("=" * 60)

    t0 = time.time()

    # Step 1: tree — if skipping with a reference image, locate the
    # nearest existing tree alongside the reference image.
    if args.skip_tree:
        tree_path = out_dir / "01_tree" / "part_tree.json"
        if not tree_path.exists():
            if args.reference_image:
                ref_dir = Path(args.reference_image).resolve().parent.parent
                cand = ref_dir / "01_tree" / "part_tree.json"
                if cand.exists():
                    tree_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(cand, tree_path)
                    print(f"[Step1] copied tree from {cand}", flush=True)
        if not tree_path.exists():
            raise SystemExit(f"--skip-tree but no tree at {tree_path}")
        print(f"[Step1] skipped; using existing {tree_path}", flush=True)
    else:
        tree_path = step_get_tree(args.description, out_dir, args.api_key, None)

    # Step 2: part images — when using an external reference image, mirror
    # the part images from the reference directory if available.
    if args.skip_images:
        image_dir = out_dir / "02_images"
        image_dir.mkdir(parents=True, exist_ok=True)
        if not any(image_dir.glob("[0-9]*.png")):
            if args.reference_image:
                src_dir = Path(args.reference_image).resolve().parent
                src_imgs = sorted(src_dir.glob("[0-9]*.png"))
                if src_imgs:
                    for s in src_imgs:
                        shutil.copy(s, image_dir / s.name)
                    print(f"[Step2] copied {len(src_imgs)} images from {src_dir}", flush=True)
        if not any(image_dir.glob("*.png")):
            raise SystemExit(f"--skip-images but no images in {image_dir}")
        print(f"[Step2] skipped; using existing {image_dir}", flush=True)
    else:
        ref = Path(args.reference_image) if args.reference_image else None
        # Step 2 (image gen) uses its own API key inside SuchuangImage.py —
        # explicitly pass None so the DeepSeek key isn't accidentally reused.
        image_dir = step_get_images(tree_path, out_dir / "02_images", None,
                                    ref, args.no_overview)

    # Step 3: meshes — when skipping with a reference image, mirror the
    # reference's cleaned meshes into our 03_meshes_raw.
    if args.skip_meshes:
        raw_mesh_dir = out_dir / "03_meshes_raw"
        raw_mesh_dir.mkdir(parents=True, exist_ok=True)
        if not any(raw_mesh_dir.glob("*.glb")):
            if args.reference_image:
                cand_dir = Path(args.reference_image).resolve().parent.parent / "03_meshes"
                if cand_dir.exists():
                    # Only copy canonical meshes (drop "_direct", "_fixed", ...)
                    for g in sorted(cand_dir.glob("*.glb")):
                        if "_" in g.stem or g.stem == "object_overview":
                            continue
                        shutil.copy(g, raw_mesh_dir / g.name)
                    print(f"[Step3] copied {len(list(raw_mesh_dir.glob('*.glb')))} canonical meshes from {cand_dir}", flush=True)
        if not any(raw_mesh_dir.glob("*.glb")):
            raise SystemExit(f"--skip-meshes but no .glb in {raw_mesh_dir}")
        print(f"[Step3] skipped; using existing {raw_mesh_dir}", flush=True)
    else:
        raw_mesh_dir = await step_meshes(image_dir, out_dir / "03_meshes_raw", args.max_gpu)

    # Step 3.5: overview mesh (separate asset, NOT a part for the agent loop).
    if args.skip_overview_mesh:
        print("[Step3.5] skipped", flush=True)
    else:
        await step_overview_mesh(image_dir, raw_mesh_dir, args.max_gpu)

    # Step 3.6: 9-view preview of the overview mesh.
    if args.skip_overview_preview:
        print("[Step3.6] skipped", flush=True)
    else:
        step_overview_preview(
            raw_mesh_dir, out_dir,
            args.render_angles, args.render_size,
            args.render_engine, args.blender,
        )

    # Step 4: filter
    if args.skip_filter:
        clean_mesh_dir = raw_mesh_dir
        print(f"[Step4] skipped; using {clean_mesh_dir}", flush=True)
    else:
        clean_mesh_dir = step_filter(raw_mesh_dir, out_dir / "03_meshes")

    # Make sure downstream tools see the cleaned meshes.
    if not args.skip_filter:
        final_mesh_dir = out_dir / "03_meshes"
        final_mesh_dir.mkdir(parents=True, exist_ok=True)
        for g in clean_mesh_dir.glob("*.glb"):
            # Drop non-canonical helpers from the downstream "03_meshes"
            if "_" in g.stem or g.stem == "object_overview":
                continue
            dst = final_mesh_dir / g.name
            if not dst.exists():
                shutil.copy(g, dst)

    # Step 4.5: render per-mesh previews (9-view collage per mesh)
    preview_dir = step_preview_meshes(
        clean_mesh_dir, out_dir,
        args.render_angles, args.render_size,
        args.render_engine, args.blender,
        skip=args.skip_preview,
    )

    # Make the mesh-preview collage the reference image for the agent loop
    # (falls back to overview PNG if no collage was produced).
    mesh_collage = preview_dir / "meshes_collage.png"
    if mesh_collage.exists():
        target_image = mesh_collage
        print(f"[Step5] using mesh collage as target: {target_image}", flush=True)
    else:
        target_image = image_dir / "object_overview.png"
        print(f"[Step5] no collage found; using overview: {target_image}", flush=True)

    # Step 5: agent loop
    if args.skip_assembly:
        asm_dir = out_dir / "04_assembly"
        if not (asm_dir / "scene_assembled.blend").exists():
            raise SystemExit(f"--skip-assembly but no scene_assembled.blend at {asm_dir}")
        print(f"[Step5] skipped; using existing {asm_dir}", flush=True)
    else:
        asm_dir = step_agent_loop(clean_mesh_dir, out_dir, args.model,
                                  args.max_rounds, target_image, args.agent_mode,
                                  skip_verifier=args.skip_verifier)

    # Step 6: render
    if args.skip_render:
        preview_path = out_dir / "06_preview" / "final_render.png"
        print(f"[Step6] skipped; expected {preview_path}", flush=True)
    else:
        preview_path = step_render(asm_dir, out_dir, args.render_angles,
                                    args.render_size, args.render_engine, args.blender)

    elapsed = time.time() - t0
    print()
    print("=" * 60)
    print(f"VIGA pipeline complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Output dir  : {out_dir}")
    print(f"Final render: {preview_path}")
    print("=" * 60)
    return 0


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())