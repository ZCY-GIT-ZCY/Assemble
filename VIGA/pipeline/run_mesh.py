"""Pipeline 的 mesh 生成入口脚本。

调用 Hunyuan3DWrapper 从 02_images 目录的零件图批量生成 3D mesh，写到
03_meshes 目录。该脚本是 pipeline 中唯一对外的 mesh 生成入口（pipeline 之外的
脚本请使用 pipeline.main.run_pipeline() 或本文件）。

用法:
    # 默认：根据 --output-dir 自动定位 02_images / 03_meshes
    python pipeline/run_mesh.py --output-dir output/test_pipeline_check

    # 显式指定图片目录与 mesh 输出目录
    python pipeline/run_mesh.py \
        --image-dir output/test_pipeline_check/02_images \
        --output-dir output/test_pipeline_check/03_meshes

    # 与全流程串联（在已有 02_images 的情况下重新生成 mesh）
    python run_pipeline.py --tree-json tree.json \
        --image-dir output/test_pipeline_check/02_images \
        --output-dir output/test_pipeline_check --skip-tree --skip-images
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.hunyuan3d_wrapper import Hunyuan3DWrapper, HUNYUAN3D_PATH  # noqa: E402


SKIP_STEMS = {"object_overview"}


def _collect_image_paths(image_dir: Path) -> dict[str, str]:
    """收集待处理的零件图。文件名（不含后缀）作为 part_id。

    object_overview 等合成预览图会被跳过——它们是参考图，不需要生成 mesh。
    """
    if not image_dir.exists():
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")

    image_dict: dict[str, str] = {}
    for p in sorted(image_dir.glob("*.png")):
        if p.stem in SKIP_STEMS:
            continue
        image_dict[p.stem] = str(p)
    if not image_dict:
        raise SystemExit(f"在 {image_dir} 中没有找到任何 PNG 图片（已排除 {SKIP_STEMS}）")
    return image_dict


def _resolve_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    image_dir = Path(args.image_dir) if args.image_dir else Path(args.output_dir) / "02_images"
    mesh_dir = Path(args.output_dir)
    return image_dir.resolve(), mesh_dir.resolve()


async def _run(args: argparse.Namespace) -> int:
    image_dir, output_root = _resolve_dirs(args)
    mesh_dir = output_root / "03_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    image_dict = _collect_image_paths(image_dir)

    print(f"Hunyuan3D 入口脚本: {HUNYUAN3D_PATH} (exists={HUNYUAN3D_PATH.exists()})")
    print(f"图片目录: {image_dir}")
    print(f"输出目录: {mesh_dir}")
    print(f"待处理图片: {len(image_dict)} 张")
    for pid, p in image_dict.items():
        print(f"  {pid}: {p}")

    wrapper = Hunyuan3DWrapper(output_dir=mesh_dir)
    results = await wrapper.generate_batch(
        image_dict,
        max_concurrent=args.max_concurrent,
        retry_failed=args.retry,
        max_retries=args.max_retries,
    )

    print("\n=== MESH GENERATION RESULTS ===")
    ok = 0
    for pid, res in sorted(results.items()):
        if res.status == "success":
            ok += 1
            print(f"  [OK]   {pid}: {res.mesh_path} (gpu {res.gpu_id}, {res.duration_seconds:.1f}s)")
        else:
            print(f"  [FAIL] {pid}: {res.error}")

    wrapper.save_results(results, str(mesh_dir / "results.json"))
    print(f"\n{ok}/{len(results)} succeeded")
    return 0 if ok == len(results) else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline 的 mesh 生成入口：批量从零件图生成 3D mesh",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="output/test_pipeline_check",
        help="输出目录（其下应有 02_images/；mesh 会写入此目录的 03_meshes/）",
    )
    parser.add_argument(
        "--image-dir", "-i",
        help="零件图目录；不指定则使用 <output-dir>/02_images",
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=3,
        help="最大并发 GPU 数（默认 3）",
    )
    parser.add_argument(
        "--retry", action="store_true", default=True,
        help="对失败任务自动重试（默认开启）",
    )
    parser.add_argument(
        "--no-retry", dest="retry", action="store_false",
        help="关闭失败重试",
    )
    parser.add_argument(
        "--max-retries", type=int, default=1,
        help="每张图片的最大重试轮数（默认 1）",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
