# 流水线说明：零件树 → 零件图 → 本地 Hunyuan3D Mesh

本文档覆盖 `VIGA/` 仓库中"从一句话描述到 3D mesh 文件"的端到端流程，**截止到 mesh 生成为止**。第 4 步（VIGA Agent Loop 组装）请参考 `Description.md` 和上游 `VIGA-release/README.md`。

---

## 1. 流程概览

```
[描述] "一个简单的桌面台灯"
   │
   ▼  text-to-image/GetTree.py        ── 步骤 1: 零件树
01_tree/part_tree.json
   │
   ▼  text-to-image/GetImage.py       ── 步骤 2: 零件图
02_images/{01,02,03}.png + object_overview.png
   │
   ▼  pipeline/run_mesh.py            ── 步骤 3: 本地 mesh
03_meshes/{01,02,03}.glb + results.json
   │
   ▼  pipeline/main.py 步骤 4          (本文档不展开)
04_assembly/...
```

完整流程可一次跑完：`python pipeline/main.py --description "..." --output-dir output/<name>`。也可以按步骤拆开跑（见 §5）。

---

## 2. 目录结构

```
VIGA/
├── pipeline/                        ← mesh 生成相关全部在这里
│   ├── main.py                      端到端流水线入口（含 4 个步骤）
│   ├── run_mesh.py                  步骤 3 独立入口（推荐用于只跑 mesh）
│   ├── hunyuan3d_wrapper.py         Hunyuan3D 调用封装（高层 API）
│   ├── gpu_scheduler.py             GPU 调度器（nvidia-smi 监控 + 任务队列）
│   └── test_pipeline.py             旧版全流程测试脚本
│
├── text-to-image/                   ← 仅含 text-to-image 脚本
│   ├── GetTree.py                   步骤 1: LLM 生成零件树
│   ├── GetImage.py                  步骤 2: T2I 生成零件图
│   └── SuchuangImage.py             T2I 辅助（去背景 / 抠图）
│
├── run_pipeline.py                  pipeline/main.py 的薄包装
└── output/                          所有产物落在 output/<name>/ 下
```

**重要约定**：`text-to-image/` 只放文生图脚本；mesh 生成相关代码统一在 `pipeline/` 下。

---

## 3. 环境准备

### 3.1 硬件 / 系统

- Linux + NVIDIA GPU（≥4 张可用，本流程默认并发 3，留 1 张给其它任务）
- `nvidia-smi` 可用（GPU 调度器会调用它查询利用率）

### 3.2 Conda 环境

需要两个独立的 conda 环境：

| 环境名 | 用途 | Python | 备注 |
|--------|------|--------|------|
| `(base)` / 系统 Python | 运行 pipeline 调度 | 任意 ≥ 3.10 | 只需安装 `pipeline` 依赖 |
| `hunyuan3d` | 跑 Hunyuan3D mesh 生成 | 按 Hunyuan3D-2.1 仓库要求 | GPU 内核运行，含 PyTorch |

Hunyuan3D 环境请按上游 `Hunyuan3D-2.1` 仓库的 README 安装。装好后用以下命令验证：

```bash
conda run -n hunyuan3d python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

应输出 `True N`（N ≥ 3）。

### 3.3 LLM API Key（步骤 1、2 用）

- 默认使用 DeepSeek。优先级：`--api-key` 参数 > `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` 环境变量 > 代码内默认值。
- 也可直接修改 `pipeline/main.py:42` 的 `DEFAULT_DEEPSEEK_API_KEY`。

### 3.4 路径配置（可选）

`pipeline/gpu_scheduler.py` 和 `pipeline/hunyuan3d_wrapper.py` 通过 `_resolve_hunyuan3d_path()` 解析 `run_hunyuan3d.py` 的位置，优先级：

1. 环境变量 `HUNYUAN3D_HOME`（指向 Hunyuan3D-2.1 仓库根目录）
2. `pipeline/` 向上 3 层 → `<grandparent>/Hunyuan3D-2.1/run_hunyuan3d.py`
3. 兜底硬编码 `/home/chengyu/Research/3D_Model_Generating/Hunyuan3D-2.1/run_hunyuan3d.py`

如果你的 Hunyuan3D 装在别处，**推荐**：

```bash
export HUNYUAN3D_HOME=/path/to/Hunyuan3D-2.1
```

---

## 4. 快速开始

### 4.1 一键跑完前 3 步

```bash
cd /home/chengyu/Research/3D_Model_Generating/VIGA
python pipeline/main.py --description "一个简单的桌面台灯" --output-dir output/lamp
```

参数：

| 参数 | 说明 |
|------|------|
| `--description` / `-d` | 物体描述（中文/英文都行） |
| `--output-dir` / `-o` | 输出根目录（默认 `output/reconstruction`） |
| `--max-gpu` | 最大并发 GPU 数（默认 7） |
| `--skip-tree` / `--skip-images` / `--skip-mesh` | 跳过对应步骤 |
| `--tree-json` | 已有零件树，跳过步骤 1 |
| `--image-dir` | 已有零件图，跳过步骤 2 |
| `--mesh-dir` | 已有 mesh，跳过步骤 3 |
| `--skip-assembly` | 跳过步骤 4（只到 mesh） |

或者用顶层包装：

```bash
python run_pipeline.py -d "一个简单的桌面台灯" -o output/lamp
```

### 4.2 单独跑 mesh 生成（步骤 3）

当 `02_images/` 已经存在，只需要重新生成 mesh 时：

```bash
conda run -n hunyuan3d python pipeline/run_mesh.py \
    --output-dir output/lamp
```

参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--output-dir` / `-o` | `output/test_pipeline_check` | 输出根目录；从 `<output-dir>/02_images` 读，写到 `<output-dir>/03_meshes` |
| `--image-dir` / `-i` | (空) | 显式指定零件图目录；不指定则用 `<output-dir>/02_images` |
| `--max-concurrent` | `3` | 最大并发 GPU 数 |
| `--no-retry` | (off) | 关闭失败重试（默认开启） |
| `--max-retries` | `1` | 每张图片的最大重试轮数 |

跳过规则：**`object_overview.png` 会被自动跳过**（它是步骤 2 输出的合成预览图，不需要 mesh）。

### 4.3 单独跑零件树 / 零件图

```bash
# 步骤 1
python text-to-image/GetTree.py \
    --description "一个简单的桌面台灯" \
    --output output/lamp/01_tree/part_tree.json

# 步骤 2
python text-to-image/GetImage.py \
    --json output/lamp/01_tree/part_tree.json \
    --output-dir output/lamp/02_images \
    --size 3:2 \
    --multi-view
```

---

## 5. 输出目录结构

以 `output/lamp/` 为例：

```
output/lamp/
├── pipeline_config.json         ← 流水线配置快照
├── 01_tree/
│   └── part_tree.json           ← 步骤 1 输出
├── 02_images/
│   ├── 01.png                   ← 步骤 2 输出（每零件一张图）
│   ├── 02.png
│   ├── 03.png
│   └── object_overview.png      ← 整体预览（mesh 步骤会跳过）
├── 03_meshes/
│   ├── 01.glb                   ← 步骤 3 输出（每零件一个 mesh）
│   ├── 02.glb
│   ├── 03.glb
│   └── results.json             ← mesh 生成的元数据（耗时 / GPU / 错误等）
└── 04_assembly/                 ← 步骤 4（VIGA Agent Loop 组装，可选）
    ├── renders/
    └── ...
```

`03_meshes/results.json` 字段示例：

```json
{
  "generated_at": "2026-06-24T17:21:45",
  "total": 3,
  "success": 3,
  "failed": 0,
  "results": {
    "01": {
      "part_id": "01",
      "image_path": "...",
      "mesh_path": ".../03_meshes/01.glb",
      "status": "success",
      "gpu_id": 0,
      "duration_seconds": 132.5
    }
  }
}
```

---

## 6. GPU 调度与并发

`pipeline/gpu_scheduler.py` 内部用 `nvidia-smi` 监控 GPU 利用率，并按以下规则派发任务：

1. 任务提交后进入 `_jobs` 队列；
2. 调度循环每秒尝试一次 `_dispatch_once`：
   - 清理已完成进程；
   - 查询空闲 GPU（`util < 30%`）；
   - 把待处理任务分发到空闲 GPU；
3. 单任务超时：默认 600 秒（10 分钟），可在 `pipeline/main.py:45` 的 `HUNYUAN_TIMEOUT` 修改。

并发上限受两个地方共同约束：
- `pipeline/run_mesh.py --max-concurrent`（或 `pipeline/main.py --max-gpu`）：决定一次跑多少张
- `pipeline/gpu_scheduler.py:31 MAX_CONCURRENT`：默认 7（与 `MAX_GPUS=8` 配合，留 1 张做系统缓冲）

调整建议：**零件图数量 ≤ GPU 数量** 时直接用 `--max-concurrent` 控制；否则调度器会自动串行排队。

---

## 7. 故障排查

### 7.1 `can't open file '.../run_hunyuan3d.py'`

Hunyuan3D 路径解析失败。检查：

```bash
python -c "
import sys
sys.path.insert(0, '/home/chengyu/Research/3D_Model_Generating/VIGA')
from pipeline.gpu_scheduler import HUNYUAN3D_PATH
print('HUNYUAN3D_PATH =', HUNYUAN3D_PATH)
print('exists =', HUNYUAN3D_PATH.exists())
"
```

如果 `exists=False`，设置环境变量：

```bash
export HUNYUAN3D_HOME=/path/to/Hunyuan3D-2.1
# 然后再跑
conda run -n hunyuan3d python pipeline/run_mesh.py ...
```

### 7.2 单卡超时 / OOM

- 减少并发：`--max-concurrent 1`
- 检查是否有其它进程占用 GPU：`nvidia-smi`
- 增大超时：改 `pipeline/main.py:45` 的 `HUNYUAN_TIMEOUT`

### 7.3 `object_overview` 被误识别为零件

当前规则是文件名（不含后缀）为 `object_overview` 的图片会被跳过。如果你的零件 ID 恰好叫这个名，把它改个名（例如 `overview_01.png`）。

### 7.4 重试机制

`pipeline/run_mesh.py` 默认开启失败重试：失败任务会用同样的 `part_id` 重新提交，调度器会自动找空闲 GPU 重跑。`results.json` 中的 `duration_seconds` 是**最后一次尝试**的耗时，不是累计。

### 7.5 想完全清空重来

```bash
rm -rf output/<name>/03_meshes
conda run -n hunyuan3d python pipeline/run_mesh.py --output-dir output/<name>
```

---

## 8. 参考

- `Description.md`：VIGA Agent Loop（步骤 4：组装与渲染）详细说明
- `VIGA-release/README.md`：上游 VIGA 仓库（agent + Blender 工具）
- `pipeline/main.py:182` 函数 `generate_3d_meshes`：步骤 3 的核心调用
- `pipeline/gpu_scheduler.py:147` 类 `GPUScheduler`：GPU 调度器实现