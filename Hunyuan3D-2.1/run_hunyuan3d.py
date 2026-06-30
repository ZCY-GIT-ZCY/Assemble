import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "hy3dshape"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "hy3dpaint"))

from hy3dshape.rembg import BackgroundRemover
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline


MODEL_PATH = "tencent/Hunyuan3D-2.1"
DEFAULT_SUBFOLDER = "hunyuan3d-dit-v2-1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a 3D mesh from a single input image using Hunyuan3D-2.1."
    )
    parser.add_argument(
        "image_path",
        type=Path,
        help="Path to the input image, e.g. ./assets/demo.png",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output.glb"),
        help="Output mesh path (.glb or .obj). Default: output.glb",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=MODEL_PATH,
        help=f"Model repository or local path. Default: {MODEL_PATH}",
    )
    parser.add_argument(
        "--subfolder",
        type=str,
        default=DEFAULT_SUBFOLDER,
        help=f"Model subfolder. Default: {DEFAULT_SUBFOLDER}",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Inference device. Default: cuda",
    )
    parser.add_argument(
        "--use-rembg",
        action="store_true",
        help="Run background removal before inference.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.image_path.exists():
        raise FileNotFoundError(f"Input image not found: {args.image_path}")

    image = Image.open(args.image_path).convert("RGBA")
    if args.use_rembg or image.mode == "RGB":
        image = BackgroundRemover()(image)

    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        args.model_path,
        subfolder=args.subfolder,
        device=args.device,
    )

    mesh = pipeline(image=image)[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(args.output))
    print(f"Saved mesh to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
