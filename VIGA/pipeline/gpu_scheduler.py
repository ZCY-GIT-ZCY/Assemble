"""
GPU调度器：管理Hunyuan3D任务的GPU分配和并发执行。

功能：
- 监控GPU的空闲状态
- 维护任务队列，支持并发执行
- 子进程运行conda环境中的Hunyuan3D
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict

# 确保可以从VIGA/VIGA-release/tools/assets/hunyuan3d.py导入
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


HUNYUAN3D_PATH = _resolve_hunyuan3d_path()
CONDA_ENV = "hunyuan3d"
MAX_GPUS = 8
MAX_CONCURRENT = 7  # 保留1块GPU给其他任务


def _safe_read_stderr(proc: "subprocess.Popen[str]", max_bytes: int = 8192) -> str:
    """非阻塞地读取子进程的 stderr，避免管道满导致调度循环卡死。"""
    if proc.stderr is None:
        return ""
    chunks = []
    total = 0
    try:
        import selectors
        sel = selectors.DefaultSelector()
        sel.register(proc.stderr, selectors.EVENT_READ)
        while True:
            ready = sel.select(timeout=0.05)
            if not ready:
                break
            data = proc.stderr.read(4096)
            if not data:
                break
            chunks.append(data)
            total += len(data)
            if total >= max_bytes:
                break
        sel.unregister(proc.stderr)
    except Exception:
        pass
    try:
        proc.stderr.close()
    except Exception:
        pass
    return "".join(chunks)


@dataclass
class GPUJob:
    """GPU任务"""
    job_id: str
    image_path: str
    output_path: str
    gpu_id: Optional[int] = None
    process: Optional[subprocess.Popen] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    returncode: Optional[int] = None
    error: Optional[str] = None


class GPUStatus:
    """GPU状态监控"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._cache: dict[int, float] = {}
        self._cache_time: float = 0
        self._cache_lock = threading.Lock()
        self._refresh_interval = 2.0  # 缓存2秒
    
    def get_gpu_utilization(self) -> dict[int, float]:
        """获取所有GPU的利用率"""
        current_time = time.time()
        
        with self._cache_lock:
            if current_time - self._cache_time < self._refresh_interval:
                return self._cache.copy()
        
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode != 0:
                return {}
            
            gpu_utils = {}
            for line in result.stdout.strip().split("\n"):
                if line.strip():
                    parts = line.split(",")
                    if len(parts) >= 2:
                        gpu_id = int(parts[0].strip())
                        util = float(parts[1].strip())
                        gpu_utils[gpu_id] = util
            
            with self._cache_lock:
                self._cache = gpu_utils
                self._cache_time = current_time
            
            return gpu_utils
        except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
            return {}
    
    def get_free_gpus(self, threshold: float = 30.0) -> list[int]:
        """返回空闲GPU列表（利用率低于阈值）"""
        gpu_utils = self.get_gpu_utilization()
        free_gpus = [gpu_id for gpu_id, util in gpu_utils.items() if util < threshold]
        return sorted(free_gpus)


class GPUScheduler:
    """
    GPU调度器，管理Hunyuan3D任务的并发执行。
    
    使用方式:
        scheduler = GPUScheduler()
        job = await scheduler.submit("input.png", "output.glb")
        await job.wait()
    """
    
    def __init__(self, max_concurrent: int = MAX_CONCURRENT):
        self.max_concurrent = max_concurrent
        self._gpu_status = GPUStatus()
        self._jobs: Dict[str, GPUJob] = {}  # 所有任务
        self._job_counter = 0
        self._lock = asyncio.Lock()
        self._running = False
        self._dispatch_task: Optional[asyncio.Task] = None
    
    def _generate_job_id(self) -> str:
        self._job_counter += 1
        return f"hy3d_{self._job_counter:04d}_{datetime.now().strftime('%H%M%S')}"
    
    async def _dispatch_loop(self):
        """调度循环"""
        while self._running:
            try:
                await self._dispatch_once()
            except Exception:
                pass
            await asyncio.sleep(1.0)
    
    async def _dispatch_once(self):
        """单次调度尝试"""
        # 1. 检查并清理已完成的任务
        finished = []
        for job_id, job in list(self._jobs.items()):
            if job.process and job.process.poll() is not None:
                finished.append(job_id)
        
        if finished:
            async with self._lock:
                for job_id in finished:
                    job = self._jobs[job_id]
                    job.finished_at = datetime.now()
                    job.returncode = job.process.poll()
                    if job.returncode != 0 and job.error is None:
                        job.error = _safe_read_stderr(job.process)[:500]
        
        # 2. 统计运行中的任务
        running_jobs = [j for j in self._jobs.values() if j.started_at and not j.finished_at]
        
        if len(running_jobs) >= self.max_concurrent:
            return
        
        # 3. 获取空闲GPU
        free_gpus = self._gpu_status.get_free_gpus()
        busy_gpus = {j.gpu_id for j in running_jobs}
        available_gpus = [g for g in free_gpus if g not in busy_gpus]
        
        if not available_gpus:
            return
        
        # 4. 启动新任务
        pending_jobs = [j for j in self._jobs.values() if not j.started_at]
        slots = min(len(available_gpus), self.max_concurrent - len(running_jobs))
        
        for i, job in enumerate(pending_jobs[:slots]):
            gpu_id = available_gpus[i]
            await self._start_job(job, gpu_id)
    
    async def _start_job(self, job: GPUJob, gpu_id: int):
        """启动单个任务"""
        job.gpu_id = gpu_id
        job.started_at = datetime.now()
        
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        
        cmd = [
            "conda", "run", "-n", CONDA_ENV,
            "python", str(HUNYUAN3D_PATH),
            str(job.image_path),
            "-o", str(job.output_path),
            "--device", "cuda"
        ]
        
        try:
            job.process = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            print(f"[GPU {gpu_id}] Started job {job.job_id}: {job.image_path}")
        except Exception as e:
            job.error = str(e)
            job.finished_at = datetime.now()
    
    async def submit(self, image_path: str, output_path: str) -> GPUJob:
        """
        提交Hunyuan3D任务
        
        Args:
            image_path: 输入图片路径
            output_path: 输出mesh路径 (.glb)
        
        Returns:
            GPUJob对象
        """
        async with self._lock:
            job = GPUJob(
                job_id=self._generate_job_id(),
                image_path=str(image_path),
                output_path=str(output_path)
            )
            self._jobs[job.job_id] = job
        
        # 如果还没有运行调度循环，启动它
        if not self._running:
            self._running = True
            self._dispatch_task = asyncio.create_task(self._dispatch_loop())
        
        # 触发一次调度
        await self._dispatch_once()
        
        return job
    
    async def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> GPUJob:
        """等待任务完成"""
        start_time = asyncio.get_event_loop().time()
        
        while True:
            async with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    raise ValueError(f"Job not found: {job_id}")
                if job.finished_at is not None:
                    return job
            
            if timeout:
                elapsed = asyncio.get_event_loop().time() - start_time
                if elapsed >= timeout:
                    raise asyncio.TimeoutError(f"Job {job_id} timed out after {timeout}s")
            
            await asyncio.sleep(2.0)
    
    def get_job_status(self, job_id: str) -> Optional[dict]:
        """获取任务状态"""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        
        status = "queued"
        if job.error:
            status = "error"
        elif job.finished_at:
            status = "completed" if job.returncode == 0 else "failed"
        elif job.started_at:
            status = "running"
        
        return {
            "job_id": job.job_id,
            "status": status,
            "gpu_id": job.gpu_id,
            "created_at": job.created_at.isoformat(),
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "finished_at": job.finished_at.isoformat() if job.finished_at else None,
            "returncode": job.returncode,
            "error": job.error,
            "image_path": job.image_path,
            "output_path": job.output_path
        }
    
    async def wait_all(self, timeout: Optional[float] = None):
        """等待所有任务完成"""
        start_time = asyncio.get_event_loop().time()
        
        while True:
            async with self._lock:
                all_done = all(j.finished_at for j in self._jobs.values())
                if all_done:
                    return
            
            if timeout:
                elapsed = asyncio.get_event_loop().time() - start_time
                if elapsed >= timeout:
                    raise asyncio.TimeoutError(f"Wait timed out after {timeout}s")
            
            await asyncio.sleep(2.0)
    
    async def stop(self):
        """停止调度器"""
        self._running = False
        if self._dispatch_task:
            self._dispatch_task.cancel()
            try:
                await self._dispatch_task
            except asyncio.CancelledError:
                pass
        
        # 终止所有运行中的任务
        async with self._lock:
            for job in self._jobs.values():
                if job.process and job.process.poll() is None:
                    job.process.terminate()
    
    @property
    def running_count(self) -> int:
        """当前运行中的任务数"""
        return len([j for j in self._jobs.values() if j.started_at and not j.finished_at])


# 全局调度器
_default_scheduler: Optional[GPUScheduler] = None


def get_scheduler() -> GPUScheduler:
    """获取全局调度器实例"""
    global _default_scheduler
    if _default_scheduler is None:
        _default_scheduler = GPUScheduler()
    return _default_scheduler


async def generate_mesh(
    image_path: str,
    output_path: str,
    scheduler: Optional[GPUScheduler] = None
) -> dict:
    """
    便捷函数：生成单个mesh
    
    Args:
        image_path: 输入图片路径
        output_path: 输出mesh路径
        scheduler: GPU调度器实例
    
    Returns:
        包含status和output_path的字典
    """
    if scheduler is None:
        scheduler = get_scheduler()
    
    job = await scheduler.submit(image_path, output_path)
    await scheduler.wait_for_job(job.job_id, timeout=600)
    
    status = scheduler.get_job_status(job.job_id)
    return {
        "status": "success" if status["status"] == "completed" else "failed",
        "job_id": job.job_id,
        "output_path": output_path if status["status"] == "completed" else None,
        "gpu_id": status["gpu_id"],
        "error": status.get("error")
    }


if __name__ == "__main__":
    # 简单测试
    async def test():
        print("GPU Status:")
        status = GPUStatus()
        utils = status.get_gpu_utilization()
        for gpu_id, util in sorted(utils.items()):
            print(f"  GPU {gpu_id}: {util}%")
        
        free_gpus = status.get_free_gpus()
        print(f"Free GPUs (util < 30%): {free_gpus}")
    
    asyncio.run(test())
