"""
Hunyuan3D封装层：提供高层接口调用本地Hunyuan3D模型进行3D重建。

功能：
- 并发生成多个mesh
- 批量处理零件图
- 错误重试机制
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

# 确保pipeline路径在sys.path中
_pipeline_root = Path(__file__).resolve().parent
if str(_pipeline_root) not in sys.path:
    sys.path.insert(0, str(_pipeline_root))


def _resolve_hunyuan3d_path() -> Path:
    """解析 Hunyuan3D run_hunyuan3d.py 的真实路径。

    优先级：
    1. 环境变量 HUNYUAN3D_HOME（Hunyuan3D-2.1 仓库根目录）
    2. 当前文件向上回溯 3 层的 VIGA 项目结构（pipeline/ -> VIGA/ -> 3D_Model_Generating/）
    3. 硬编码的常见位置（/home/chengyu/Research/3D_Model_Generating/Hunyuan3D-2.1）
    """
    env_home = os.environ.get("HUNYUAN3D_HOME")
    if env_home:
        candidate = Path(env_home) / "run_hunyuan3d.py"
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"HUNYUAN3D_HOME={env_home} 指向的目录中找不到 run_hunyuan3d.py: {candidate}"
        )

    candidates = [
        Path(__file__).resolve().parent.parent.parent / "Hunyuan3D-2.1" / "run_hunyuan3d.py",
        Path("/home/chengyu/Research/3D_Model_Generating/Hunyuan3D-2.1/run_hunyuan3d.py"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "找不到 Hunyuan3D 的 run_hunyuan3d.py。请通过环境变量 HUNYUAN3D_HOME "
        "指向 Hunyuan3D-2.1 仓库根目录（应包含 run_hunyuan3d.py）。"
    )


# 导入gpu_scheduler
from gpu_scheduler import GPUScheduler, get_scheduler


HUNYUAN3D_PATH = _resolve_hunyuan3d_path()
DEFAULT_OUTPUT_DIR = Path("output/meshes")
DEFAULT_TIMEOUT = 600  # 10分钟


@dataclass
class MeshResult:
    """单个mesh生成结果"""
    part_id: str
    image_path: str
    mesh_path: Optional[str]
    status: str  # success, failed, timeout
    error: Optional[str] = None
    gpu_id: Optional[int] = None
    duration_seconds: Optional[float] = None


class Hunyuan3DWrapper:
    """
    Hunyuan3D封装类，提供高层API进行批量mesh生成。
    
    使用方式:
        wrapper = Hunyuan3DWrapper(output_dir="output/meshes")
        results = await wrapper.generate_batch(image_dict)  # {part_id: image_path}
    """
    
    def __init__(
        self,
        output_dir: Optional[Path] = None,
        scheduler: Optional[GPUScheduler] = None,
        timeout: int = DEFAULT_TIMEOUT,
        use_rembg: bool = True
    ):
        self.output_dir = output_dir or DEFAULT_OUTPUT_DIR
        self.scheduler = scheduler
        self.timeout = timeout
        self.use_rembg = use_rembg
    
    @property
    def scheduler(self) -> GPUScheduler:
        if self._scheduler is None:
            self._scheduler = get_scheduler()
        return self._scheduler
    
    @scheduler.setter
    def scheduler(self, value: Optional[GPUScheduler]):
        self._scheduler = value
    
    def _get_mesh_path(self, part_id: str) -> Path:
        """生成mesh输出路径"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir / f"{part_id}.glb"
    
    async def generate_single(
        self,
        part_id: str,
        image_path: str,
        output_path: Optional[str] = None
    ) -> MeshResult:
        """
        生成单个零件的mesh
        
        Args:
            part_id: 零件ID
            image_path: 输入图片路径
            output_path: 可选的输出路径
        
        Returns:
            MeshResult对象
        """
        start_time = datetime.now()
        mesh_path = output_path or str(self._get_mesh_path(part_id))
        
        try:
            # 检查输入文件
            img_path = Path(image_path)
            if not img_path.exists():
                return MeshResult(
                    part_id=part_id,
                    image_path=image_path,
                    mesh_path=None,
                    status="failed",
                    error=f"Input image not found: {image_path}"
                )
            
            # 提交任务
            job = await self.scheduler.submit(str(img_path), mesh_path)
            
            # 等待完成
            await self.scheduler.wait_for_job(job.job_id, timeout=self.timeout)
            
            # 获取状态
            status_info = self.scheduler.get_job_status(job.job_id)
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            if status_info["status"] == "completed":
                # 验证输出文件
                output_file = Path(mesh_path)
                if output_file.exists():
                    return MeshResult(
                        part_id=part_id,
                        image_path=image_path,
                        mesh_path=mesh_path,
                        status="success",
                        gpu_id=status_info["gpu_id"],
                        duration_seconds=duration
                    )
                else:
                    return MeshResult(
                        part_id=part_id,
                        image_path=image_path,
                        mesh_path=None,
                        status="failed",
                        error="Output mesh file not found after completion",
                        gpu_id=status_info["gpu_id"],
                        duration_seconds=duration
                    )
            else:
                return MeshResult(
                    part_id=part_id,
                    image_path=image_path,
                    mesh_path=None,
                    status="failed",
                    error=status_info.get("error") or f"Process failed with code {status_info.get('returncode')}",
                    gpu_id=status_info["gpu_id"],
                    duration_seconds=duration
                )
        
        except asyncio.TimeoutError:
            return MeshResult(
                part_id=part_id,
                image_path=image_path,
                mesh_path=None,
                status="timeout",
                error=f"Generation timed out after {self.timeout}s",
                duration_seconds=self.timeout
            )
        except Exception as e:
            return MeshResult(
                part_id=part_id,
                image_path=image_path,
                mesh_path=None,
                status="failed",
                error=str(e),
                duration_seconds=(datetime.now() - start_time).total_seconds()
            )
    
    async def generate_batch(
        self,
        image_dict: dict[str, str],
        max_concurrent: int = 7,
        retry_failed: bool = True,
        max_retries: int = 2
    ) -> dict[str, MeshResult]:
        """
        批量生成mesh
        
        Args:
            image_dict: 字典 {part_id: image_path}
            max_concurrent: 最大并发数
            retry_failed: 是否重试失败任务
            max_retries: 最大重试次数
        
        Returns:
            字典 {part_id: MeshResult}
        """
        results: dict[str, MeshResult] = {}
        
        # 注意：调度器会自动启动调度循环，不需要手动start()
        
        try:
            # 第一轮：生成所有mesh
            tasks = {
                part_id: asyncio.create_task(
                    self.generate_single(part_id, img_path)
                )
                for part_id, img_path in image_dict.items()
            }
            
            # 等待所有任务完成
            for part_id, task in tasks.items():
                try:
                    results[part_id] = await task
                except Exception as e:
                    results[part_id] = MeshResult(
                        part_id=part_id,
                        image_path=image_dict[part_id],
                        mesh_path=None,
                        status="failed",
                        error=f"Task error: {str(e)}"
                    )
            
            # 重试失败的任务
            if retry_failed:
                failed = {
                    pid: results[pid].image_path
                    for pid, res in results.items()
                    if res.status != "success"
                }
                
                for retry_round in range(max_retries):
                    if not failed:
                        break
                    
                    print(f"Retrying {len(failed)} failed tasks (round {retry_round + 1})...")
                    
                    retry_tasks = {
                        part_id: asyncio.create_task(
                            self.generate_single(part_id, img_path)
                        )
                        for part_id, img_path in failed.items()
                    }
                    
                    for part_id, task in retry_tasks.items():
                        try:
                            results[part_id] = await task
                            if results[part_id].status == "success":
                                del failed[part_id]
                        except Exception as e:
                            results[part_id] = MeshResult(
                                part_id=part_id,
                                image_path=failed[part_id],
                                mesh_path=None,
                                status="failed",
                                error=f"Retry error: {str(e)}"
                            )
        finally:
            pass  # 调度器会自动停止
        
        return results
    
    async def generate_from_image_dir(
        self,
        image_dir: Path,
        output_dir: Optional[Path] = None,
        pattern: str = "*.png"
    ) -> dict[str, MeshResult]:
        """
        从图片目录批量生成mesh
        
        Args:
            image_dir: 图片目录
            output_dir: mesh输出目录
            pattern: 图片匹配模式
        
        Returns:
            字典 {part_id: MeshResult}
        """
        if output_dir:
            self.output_dir = output_dir
        
        image_dict = {}
        for img_path in sorted(image_dir.glob(pattern)):
            part_id = img_path.stem  # 使用文件名作为part_id
            image_dict[part_id] = str(img_path)
        
        return await self.generate_batch(image_dict)
    
    def save_results(self, results: dict[str, MeshResult], output_path: str):
        """保存生成结果到JSON文件"""
        output = {
            "generated_at": datetime.now().isoformat(),
            "total": len(results),
            "success": sum(1 for r in results.values() if r.status == "success"),
            "failed": sum(1 for r in results.values() if r.status != "success"),
            "results": {
                part_id: {
                    "part_id": r.part_id,
                    "image_path": r.image_path,
                    "mesh_path": r.mesh_path,
                    "status": r.status,
                    "error": r.error,
                    "gpu_id": r.gpu_id,
                    "duration_seconds": r.duration_seconds
                }
                for part_id, r in results.items()
            }
        }
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with output_file.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to: {output_file}")


# 便捷函数
_default_wrapper: Optional[Hunyuan3DWrapper] = None


def get_wrapper(
    output_dir: Optional[Path] = None,
    max_concurrent: int = 7
) -> Hunyuan3DWrapper:
    """获取全局Hunyuan3DWrapper实例"""
    global _default_wrapper
    if _default_wrapper is None or output_dir is not None:
        _default_wrapper = Hunyuan3DWrapper(
            output_dir=output_dir,
            scheduler=GPUScheduler(max_concurrent=max_concurrent)
        )
    return _default_wrapper


async def batch_generate_meshes(
    image_dict: dict[str, str],
    output_dir: Optional[Path] = None,
    max_concurrent: int = 7
) -> dict[str, MeshResult]:
    """
    便捷函数：批量生成mesh
    
    Args:
        image_dict: 字典 {part_id: image_path}
        output_dir: 输出目录
        max_concurrent: 最大并发数
    
    Returns:
        字典 {part_id: MeshResult}
    """
    wrapper = get_wrapper(output_dir, max_concurrent)
    return await wrapper.generate_batch(image_dict)


if __name__ == "__main__":
    # 简单测试
    async def test():
        print(f"Hunyuan3D path: {HUNYUAN3D_PATH}")
        print(f"Exists: {HUNYUAN3D_PATH.exists()}")
    
    asyncio.run(test())
