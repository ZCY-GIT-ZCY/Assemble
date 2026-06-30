"""
从文本或图像描述生成适合 3D 零件拆分的树状 JSON。

用法:
  python GetTree.py --description "一把人体工学办公椅" --output "output/tree.json"

说明:
  - 调用 deepseek v4 flash API
  - 输出为一个 JSON 文件，描述整体物体与零件层级关系
  - 你可以在代码中填写 API Key
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import requests

# ============================================
# 请在这里填写你的 API Key
# ============================================
API_KEY = "sk-2eb0ae881684429386ff6868bd39cf65"
# ============================================

MODEL = "deepseek-v4-flash"
BASE_URL = "https://api.deepseek.com/chat/completions"

SYSTEM_PROMPT = """你是一个专门为 3D 物体生成做零件拆分的建模规划助手。

你的任务是把用户给出的物体描述拆分成一个“适合生成与装配”的树状零件结构。
要求：
1. 输出必须是严格 JSON，不能包含 markdown、解释、代码块或额外文本。
2. 只输出一个 JSON 对象。
3. 零件划分要符合真实物体的装配逻辑，尽量使用可生成、可组合、可复用的零件。
4. 树的父子关系表示装配/连接层级：父节点是更大的组件，子节点是它的组成部分。
5. 不要拆得过碎；优先保持适合后续 image2 / mesh 生成的中等粒度，例如椅子、桌子这种常见物体就不需要拆分成零件。
6. 每个节点都要包含 part_id、name、description、children。
7. children 必须是数组；叶子节点 children 为空数组 []。
8. part_id 必须使用层级编号格式，推荐形式为 01、01_01、01_02_01。
   - 第一层从 01 开始编号
   - 同一父节点下的子节点从 01 开始编号
   - 子节点编号只表示其在父节点下的顺序，不要求全局连续
   - 例如：第一个一级部件是 01，第二个一级部件是 02；
     01 的第一个子部件是 01_01，第二个子部件是 01_02；
     01_02 的第一个子部件是 01_02_01
9. 输出内容应当尽量稳定、确定、易于程序解析。

重要的建树原则：
- 如果某个零件在真实物体中是重复出现的可复用部件，只需要在树上保留一个代表节点，不要按数量展开成多个相同节点。
- 典型示例包括车轮、螺丝、支脚、按钮、灯珠、叶片、装饰件等重复结构；例如汽车的四个轮子只建一个“轮子”节点，风扇的多个扇叶/螺丝如果结构一致也只建一个代表节点。
- 如果需要表达整体装配关系，可以在 description 中注明“该零件在整机中有多个同类实例/对称实例”，但不要在 children 中重复创建多个同名节点。
- 只有当重复零件在功能、尺寸、位置或结构上明显不一致，且对重建有必要时，才分别拆成多个节点。

JSON 格式要求如下：
{
  "name": "object_name",
  "description": "overall object description",
  "parts": [
    {
      "part_id": "01",
      "name": "main_component",
      "description": "...",
      "children": [
        {
          "part_id": "01_01",
          "name": "sub_component",
          "description": "...",
          "children": []
        }
      ]
    }
  ]
}

补充规则：
- 拆分粒度宁大勿小，禁止把零件拆得过细。例如一辆汽车只需要拆成“车身”和“轮子”两个叶子节点即可，不要继续把车身再拆成前盖、车门、底盘、内饰等独立节点，也不要把轮子拆成轮毂、轮胎、螺栓等。
- 同样地，一台风扇只需要拆成“外壳+支架”“扇叶”“底座”“按钮/旋钮”等少数节点，除非某个子部件在功能或结构上有显著差异，否则不要继续往下细分。
- 如果用户描述的物体比较简单，宁可少拆一些或不拆。
- 当一个物体的拓扑过于复杂，不便于重建算法从一个视图利用2D先验重建时，才进行拆分，比如一把椅子这种就不必要拆分，而一辆车可以拆分成轮子和车身。
- 如果某个部件是明显的装配件，允许在其 children 下继续拆分。
- 如果有明确的功能模块、对称部件、支撑件、连接件、可动件，应优先拆出来。
- 需要尽量让后续单独生成的 mesh 最终能够拼回整体。
- 对每个零件，都应尽可能给出详细的description，描述应着重包括零件的形状、材质、颜色、表面处理等信息。
"""

USER_PROMPT_TEMPLATE = """请根据下面的物体描述，生成一个适合 3D 生成与装配的树状 JSON。

物体描述：
{description}

输出要求：
- 只输出严格 JSON
- 不要输出 markdown、解释或额外字符
- 必须包含 name、description、parts
- parts 是树状结构，节点必须含 part_id、name、description、children
- part_id 必须采用层级编号格式，例如 01、01_01、01_02_01
- 同一父节点下的子节点编号从 01 开始按顺序递增
"""


def extract_json(text: str) -> Dict[str, Any]:
    """尽量从模型返回文本中提取 JSON。"""
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        return json.loads(match.group(0))

    raise ValueError("模型返回内容中未找到可解析的 JSON")


def normalize_part_ids(data: Dict[str, Any]) -> Dict[str, Any]:
    """把 part_id 规范成层级编号格式，避免模型偶发输出不一致。"""

    def walk(parts: list[Dict[str, Any]], prefix: str = "") -> None:
        for idx, part in enumerate(parts, start=1):
            current_id = f"{prefix}_{idx:02d}" if prefix else f"{idx:02d}"
            part["part_id"] = current_id
            children = part.get("children", [])
            if isinstance(children, list) and children:
                walk(children, current_id)
            else:
                part["children"] = []

    parts = data.get("parts", [])
    if isinstance(parts, list):
        walk(parts)
    else:
        data["parts"] = []
    return data


def call_deepseek(description: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """调用 DeepSeek API 生成树状 JSON。"""
    key = api_key or API_KEY
    if not key or key == "YOUR_DEEPSEEK_API_KEY_HERE":
        raise ValueError("请先在代码中的 API_KEY 位置填写你的 DeepSeek API Key")

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    user_prompt = USER_PROMPT_TEMPLATE.format(description=description.strip())

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "stream": False,
        "response_format": {"type": "json_object"},
    }

    resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    content = data["choices"][0]["message"]["content"]
    tree_data = extract_json(content)
    return normalize_part_ids(tree_data)


def save_json(data: Dict[str, Any], output_path: str) -> str:
    """保存 JSON 文件到指定路径。"""
    path = Path(output_path)
    if path.suffix.lower() != ".json":
        path = path.with_suffix(".json")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="调用 DeepSeek 生成树状零件 JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python GetTree.py --description "一把人体工学办公椅" --output "outputs/office_chair.json"
  python GetTree.py -d "一台台式风扇" -o "tree.json"
        """,
    )
    parser.add_argument("--description", "-d", required=True, help="要生成的物体简单描述")
    parser.add_argument("--output", "-o", required=True, help="输出 JSON 文件路径")
    parser.add_argument("--api-key", default=None, help="可选：覆盖代码中的 API Key")

    args = parser.parse_args()

    tree_data = call_deepseek(args.description, api_key=args.api_key)
    output_file = save_json(tree_data, args.output)
    print(f"已生成树状 JSON: {output_file}")
    print(json.dumps(tree_data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
