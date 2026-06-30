"""批量根据零件树 JSON 并发生成零件视图图片。"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from SuchuangImage import generate_image

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

PROMPT_PREFIX = (
    "你正在为3D重建流程生成高一致性的零件参考图。"
    "【硬性约束】整张图必须是纯白背景(#FFFFFF)，画面中【只能】出现当前要求的那一个物体（整体或单个零件），"
    "【严禁】出现任何场景、桌面、地板、墙壁、家具、植物、人物、阴影、阴影投影、其他零件、"
    "重影、镜面反射、文字、标注、水印、边框、色块、渐变。"
    "物体【必须】居中、完整、不被裁切；外轮廓要清晰锐利，便于后续提取。"
    "目标是帮助后续重建，因此要保留外形、主要结构和比例关系，弱化微小装饰细节。"
    "同一整机下生成的所有图片必须风格统一、视角统一、光照统一（建议柔和的均匀正面光照，无强光斑）、背景统一（纯白）。"
)

SINGLE_VIEW_REQUIREMENT = (
    "请生成该零件的单张参考图，【必须】满足：【仅显示这一个零件、纯白背景(#FFFFFF)、无任何场景/桌面/环境物】。"
    "主体居中、构图清晰、比例准确；外轮廓要清晰锐利。"
    "请输出最能代表零件整体外形的斜视角（建议约30度俯仰，能同时看到正面+侧面+顶部），"
    "【禁止】拼图、分栏、多视角合成、单正面平面图。"
    "视角要稳定、统一，并尽量与整机参考图中的整体视角语言一致。"
)

MULTI_VIEW_REQUIREMENT = (
    "请在一张图片中同时生成该零件的6个视角图，排成整齐的拼图版式，"
    "整张图必须使用3:2画布比例。"
    "六个视角建议分别为前视、后视、左视、右视、上视、下视；"
    "如果零件结构不适合某一视角，可以用等价的互补视角替代，但必须明确是6个不同视角。"
    "每个视角都要独立清晰、主体居中、彼此有明显区分，且保持同一零件的外观一致性。"
)

OBJECT_OVERVIEW_REQUIREMENT = (
    "请生成这个物体的一张清晰参考图，【必须】满足：【仅显示这一个物体整体、纯白背景(#FFFFFF)、"
    "无任何场景/桌面/家具/环境物/室内背景】。"
    "外轮廓清晰锐利、主体居中、构图清晰、整体比例准确，无阴影投影。"
    "优先选择能同时看到正面、侧面、顶面的斜视角（约30度俯仰），【禁止】拼图、分栏、多视角合成。"
    "这张整机图要尽量客观表达整机真实结构，作为后续所有零件图的风格和视角基准。"
)


def build_object_overview_requirement(multi_view: bool) -> str:
    if multi_view:
        return (
            "请先生成整个物体的6个角度视图拼图，作为后续零件生成的统一参考基准。"
            "整张图必须干净、白底、无文字、无标注、无水印、无杂物，且只展示这一整个物体。"
            "六个视角应尽量覆盖前后左右上下或等价的互补方向，每个视角都要清晰、主体居中、结构一致。"
            "这张整机图要尽量客观表达整机真实结构，作为后续所有零件图的风格和视角基准。"
        )
    return OBJECT_OVERVIEW_REQUIREMENT


def load_tree(json_path: str) -> Dict[str, Any]:
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_leaf_parts(node: Dict[str, Any]) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    children = node.get("children", [])
    if isinstance(children, list) and children:
        for child in children:
            if isinstance(child, dict):
                parts.extend(collect_leaf_parts(child))
        return parts
    return [node]


def collect_leaf_parts_from_tree(tree: Dict[str, Any]) -> List[Dict[str, Any]]:
    leaf_parts: List[Dict[str, Any]] = []
    for part in tree.get("parts", []):
        if isinstance(part, dict):
            leaf_parts.extend(collect_leaf_parts(part))
    return leaf_parts


def build_prompt(tree: Dict[str, Any], part: Dict[str, Any], multi_view: bool = False, reference_mode: bool = False) -> str:
    part_name = part.get("name", "未知零件")
    part_id = part.get("part_id", "unknown")
    part_desc = part.get("description", "")
    tree_text = json.dumps(tree, ensure_ascii=False, indent=2)
    if reference_mode:
        view_requirement = build_object_overview_requirement(multi_view)
    else:
        view_requirement = MULTI_VIEW_REQUIREMENT if multi_view else SINGLE_VIEW_REQUIREMENT
    return (
        f"{PROMPT_PREFIX}\n\n"
        f"零件树 JSON如下，请结合上下文理解当前零件所属关系：\n{tree_text}\n\n"
        f"当前零件信息：\n"
        f"part_id: {part_id}\n"
        f"part_name: {part_name}\n"
        f"part_description: {part_desc}\n\n"
        f"{view_requirement}\n\n"
        f"请不要输出拼图版、多视角合成图，也不要输出单个零件特写。"
    )


async def generate_overview(tree: Dict[str, Any], output_dir: Path, api_key: Optional[str], size: str, multi_view: bool) -> Dict[str, Any]:
    overview_part = {
        "part_id": "object_overview",
        "name": tree.get("name", "整体物体"),
        "description": tree.get("description", ""),
    }
    prompt = build_prompt(tree, overview_part, multi_view=multi_view, reference_mode=True)
    output_path = output_dir / "object_overview.png"

    def _call() -> Dict[str, Any]:
        return generate_image(
            prompt=prompt,
            size=size,
            api_key=api_key,
            output_file=str(output_path),
        )

    result = await asyncio.to_thread(_call)
    result["part_id"] = overview_part["part_id"]
    result["part_name"] = overview_part["name"]
    result["output_file"] = str(output_path)
    return result


async def generate_one(part: Dict[str, Any], tree: Dict[str, Any], output_dir: Path, api_key: Optional[str], size: str, multi_view: bool, reference_image: Optional[str]) -> Dict[str, Any]:
    prompt = build_prompt(tree, part, multi_view=multi_view)
    part_id = part.get("part_id", "unknown")
    output_path = output_dir / f"{part_id}.png"

    if reference_image and not os.path.isfile(reference_image):
        raise RuntimeError(f"参考图不存在，终止零件生成以避免浪费 API 预算: {reference_image}")

    def _call() -> Dict[str, Any]:
        return generate_image(
            prompt=prompt,
            size=size,
            image_files=[reference_image] if reference_image else None,
            api_key=api_key,
            output_file=str(output_path),
        )

    result = await asyncio.to_thread(_call)
    result["part_id"] = part_id
    result["part_name"] = part.get("name", "")
    result["output_file"] = str(output_path)
    return result



async def generate_all(tree_path: str, output_dir: str, api_key: Optional[str], size: str, multi_view: bool, no_overview: bool) -> List[Dict[str, Any]]:
    tree = load_tree(tree_path)
    leaf_parts = collect_leaf_parts_from_tree(tree)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reference_image: Optional[str] = None
    if not no_overview:
        overview_result = await generate_overview(tree, out_dir, api_key, size, multi_view)
        if overview_result.get("code") != 200:
            print(f"[ERROR] 整机参考图生成失败 ({overview_result.get('msg')})，终止任务，避免浪费 API 预算。")
            return []
        reference_image = overview_result.get("output_file")

    tasks = [generate_one(part, tree, out_dir, api_key, size, multi_view, reference_image) for part in leaf_parts]
    if not tasks:
        return []

    results: List[Dict[str, Any]] = []
    iterator = tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Generating") if tqdm is not None else asyncio.as_completed(tasks)
    for coro in iterator:
        try:
            results.append(await coro)
        except Exception as e:
            results.append({"code": 500, "msg": f"零件生成异常: {e}", "part_id": "unknown"})

    results.sort(key=lambda x: x.get("part_id", ""))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="根据树状 JSON 并发生成叶子零件六视角拼图")
    parser.add_argument("--json", "-j", required=True, help="树状 JSON 文件路径")
    parser.add_argument("--output-dir", "-o", required=True, help="图片输出目录")
    parser.add_argument("--api-key", "-k", default=None, help="API 密钥 (可选)")
    parser.add_argument("--size", "-s", default="1:1", choices=["auto", "1:1", "3:2", "2:3", "16:9", "9:16", "4:3", "3:4", "21:9", "9:21", "1:3", "3:1", "2:1", "1:2"], help="输出图像比例")
    parser.add_argument("--multi-view", action="store_true", help="启用单图多视角生成")
    parser.add_argument("--no-overview", action="store_true", help="跳过整体物体六视角拼图生成")

    args = parser.parse_args()
    results = asyncio.run(generate_all(args.json, args.output_dir, args.api_key, args.size, args.multi_view, args.no_overview))
    print(json.dumps({"code": 200, "msg": "all done", "results": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
