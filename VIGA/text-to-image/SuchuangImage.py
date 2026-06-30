"""
图像生成API转接服务
将请求转发至 https://api.wuyinkeji.com/api/async/image_gpt
支持命令行调用和模块导入
"""
import os
import time
import base64
import json
import re
import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
from pathlib import Path
from typing import Optional, List, Union

# ============================================
# 请在这里填写你的 API Key 和配置
# ============================================
API_KEY = "uDMioQN9tqUVneqCBwjAdCvTrF"
# ============================================

# API基础URL
BASE_URL = "https://api.wuyinkeji.com/api/async/image_gpt"

# 图片查询接口
QUERY_URL = "https://api.wuyinkeji.com/api/async/detail"

# 免费图床API (用于上传本地图片)
IMGBB_API_URL = "https://api.imgbb.com/1/upload"


def _safe_json_loads(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        if start == -1:
            raise
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    return json.loads(text[start:idx + 1])
        raise


def upload_to_imgbb(image_path: str) -> Optional[str]:
    """上传本地图片到 imgbb 图床，返回 URL"""
    try:
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        resp = requests.post(
            IMGBB_API_URL,
            data={
                "key": "b55f78c0e29e55e06bd1e38c56b2ee5f",  # 公开的测试key
                "image": image_data,
            },
            timeout=30
        )
        resp.raise_for_status()
        result = resp.json()

        if result.get("success"):
            return result["data"]["url"]

        print(f"图床返回失败: {result}")
    except Exception as e:
        print(f"图床上传异常: {e}")
    return None


def get_image_urls(images: List[Union[str, Path]], require_upload: bool = False) -> List[str]:
    """处理图片输入，返回URL列表。支持本地路径和URL两种输入"""
    urls = []

    for img in images:
        img_str = str(img)

        # 如果是本地文件路径，优先尝试上传到图床；失败则按需直接中断
        if os.path.isfile(img_str):
            print(f"正在上传本地图片: {img_str}")
            url = upload_to_imgbb(img_str)
            if url:
                urls.append(url)
                print(f"上传成功: {url}")
            else:
                print(f"上传失败: {img_str}")
                if require_upload:
                    raise RuntimeError(f"图床上传失败，无法继续: {img_str}")
                urls.append(img_str)
                print(f"改为直接传本地路径兜底: {img_str}")
        else:
            # 已经是URL，直接添加
            urls.append(img_str)

    return urls


def generate_image(
    prompt: str,
    size: str = "auto",
    urls: Optional[List[str]] = None,
    image_files: Optional[List[Union[str, Path]]] = None,
    api_key: Optional[str] = None,
    poll_interval: int = 5,
    max_polls: int = 120,
    output_file: str = None
) -> dict:
    """
    调用图像生成API并等待获取图片

    参数:
        prompt: 提示词 (必填)
        size: 输出图像比例，可选值: auto、1:1、3:2、2:3、16:9、9:16、4:3、3:4、21:9、9:21、1:3、3:1、2:1、1:2
        urls: 参考图片的URL列表，支持多张图片 (可选)
        image_files: 直接上传的本地参考图文件列表 (可选)
        api_key: API密钥，如不填则使用全局API_KEY
        poll_interval: 轮询间隔(秒)
        max_polls: 最大轮询次数
        output_file: 自定义输出文件名

    返回:
        dict: 包含图片路径的结果
    """
    key = api_key or API_KEY

    if key == "YOUR_API_KEY_HERE":
        raise ValueError("请先在代码中设置你的API密钥")

    headers = {
        "Authorization": key,
    }

    data = {
        "prompt": prompt
    }

    if size and size != "auto":
        data["size"] = size

    if urls:
        data["urls"] = json.dumps(urls, ensure_ascii=False)

    files = None
    opened_files = []
    if image_files:
        files = []
        for idx, image_file in enumerate(image_files):
            file_path = Path(image_file)
            if not file_path.is_file():
                raise FileNotFoundError(f"参考图不存在: {file_path}")
            f = open(file_path, "rb")
            opened_files.append(f)
            files.append(("image", (file_path.name, f, "image/png")))

    try:
        # 1. 提交任务
        try:
            if files:
                response = requests.post(
                    BASE_URL,
                    headers=headers,
                    data=data,
                    files=files,
                    timeout=30,
                    verify=False,
                )
            else:
                headers_json = {**headers, "Content-Type": "application/json"}
                response = requests.post(
                    BASE_URL,
                    headers=headers_json,
                    json=data,
                    timeout=30,
                    verify=False,
                )
            response.raise_for_status()
            result = _safe_json_loads(response.text)
        except requests.exceptions.RequestException as e:
            return {"code": 500, "msg": f"请求失败: {str(e)}", "image_path": None}

        # 检查提交是否成功
        if result.get("code") != 200:
            return {"code": result.get("code", 500), "msg": result.get("msg", "提交失败"), "image_path": None}

        task_id = result.get("data", {}).get("id")
        if not task_id:
            return {"code": 500, "msg": "未获取到任务ID", "image_path": None}

        # 2. 后台轮询查询结果
        for i in range(max_polls):
            time.sleep(poll_interval)

            try:
                query_resp = requests.get(
                    QUERY_URL,
                    params={"key": key, "id": task_id},
                    timeout=30,
                    verify=False,
                )

                if query_resp.status_code == 200:
                    query_result = _safe_json_loads(query_resp.text)
                    result_list = query_result.get("data", {}).get("result")

                    if result_list and len(result_list) > 0:
                        image_url = result_list[0]
                        return download_and_save_image(image_url, output_file)

                    # 检查任务是否失败
                    status = query_result.get("data", {}).get("status")
                    if status in [-1, 3, 4, 5]:
                        message = query_result.get("data", {}).get("message", "任务失败")
                        return {"code": 500, "msg": f"任务失败: {message}", "image_path": None}

            except Exception as e:
                print(f"[轮询 {i+1}/{max_polls}] 网络异常: {type(e).__name__}: {e}", flush=True)

        # 轮询结束未获取到图片
        return {"code": 404, "msg": "轮询超时，图片尚未生成完成", "image_path": None}
    finally:
        for f in opened_files:
            try:
                f.close()
            except Exception:
                pass  # 无关紧要，忽略


def download_and_save_image(image_url: str, output_file: str = None) -> dict:
    """下载并保存图片（带重试）"""
    if not output_file:
        output_file = "generated_image.png"

    # 根据URL或Content-Type确定扩展名
    ext = Path(image_url).suffix.lower()
    if not ext or ext not in [".png", ".jpg", ".jpeg", ".webp"]:
        ext = ".png"
    if not output_file.endswith(ext):
        output_file += ext

    last_err = None
    # 3 次重试，处理 scapi.net 这类随机 SSL 残断
    for attempt in range(1, 4):
        try:
            session = requests.Session()
            resp = session.get(
                image_url,
                timeout=(10, 30),  # (connect, read)
                stream=True,
                verify=False,
                headers={"Connection": "close"},
            )
            resp.raise_for_status()
            with open(output_file, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            session.close()
            print(f"成功: 图片已保存到 {output_file}")
            return {"code": 200, "msg": "成功", "image_path": output_file, "image_url": image_url}
        except Exception as e:
            last_err = e
            print(f"[下载重试 {attempt}/3] {type(e).__name__}: {e}", flush=True)
            time.sleep(5 * attempt)
            continue

    return {"code": 500, "msg": f"下载失败 (重试3次后): {last_err}", "image_path": None}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="调用图像生成API (api.wuyinkeji.com)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
可用尺寸选项:
  auto  3:2   2:3   16:9  9:16  4:3   3:4
  21:9  9:21  1:3   3:1   2:1   1:2   1:1

使用示例:
  python SuchuangImage.py -p "一只可爱的猫咪"
  python SuchuangImage.py -p "风景画" -s 16:9
  python SuchuangImage.py -p "图片描述" -u "ref.jpg"           # 本地图片
  python SuchuangImage.py -p "图片描述" -u "https://..."       # 网络URL
  python SuchuangImage.py -p "图片描述" -u "a.jpg" "b.jpg"    # 多张本地图片
        """
    )

    parser.add_argument("--prompt", "-p", required=True, help="图片描述/提示词 (必填)")
    parser.add_argument(
        "--size", "-s", default="auto",
        choices=["auto", "1:1", "3:2", "2:3", "16:9", "9:16", "4:3", "3:4",
                 "21:9", "9:21", "1:3", "3:1", "2:1", "1:2"],
        help="输出图像比例 (默认: auto)"
    )
    parser.add_argument("--urls", "-u", nargs="+", default=None, help="参考图片的URL列表 (可选)")
    parser.add_argument("--api-key", "-k", default=None, help="API密钥 (可选)")
    parser.add_argument("--output", "-o", default=None, help="输出文件名 (可选)")
    parser.add_argument("--interval", "-i", type=int, default=5, help="轮询间隔秒数 (默认: 5)")
    parser.add_argument("--max-polls", "-m", type=int, default=120, help="最大轮询次数 (默认: 120)")

    args = parser.parse_args()

    result = generate_image(
        prompt=args.prompt,
        size=args.size,
        urls=args.urls,
        api_key=args.api_key,
        poll_interval=args.interval,
        max_polls=args.max_polls,
        output_file=args.output
    )

    print("\n最终结果:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
