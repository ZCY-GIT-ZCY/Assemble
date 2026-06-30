#!/bin/bash
# Hunyuan3D-2.1 安装脚本（pip + 清华源）

set -e

# 配置
ENV_NAME="hunyuan3d"
PROJECT_DIR="/home/chengyu/Research/3D_Model_Generating/Hunyuan3D-2.1"
CONDA_BIN="/home/chengyu/miniconda3/bin/conda"
PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

# 辅助函数：使用 conda 环境执行命令
conda_run() {
    $CONDA_BIN run -n $ENV_NAME "$@"
}

echo "=========================================="
echo "Hunyuan3D-2.1 安装脚本"
echo "=========================================="

# 1. 创建 conda 环境
echo "[1/7] 创建 conda 环境..."
$CONDA_BIN create -n $ENV_NAME python=3.10 -y

# 2. 安装 PyTorch
echo "[2/7] 安装 PyTorch 2.5.1 + CUDA 12.4..."
conda_run pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# 3. 安装 requirements
echo "[3/7] 安装 requirements.txt（清华源）..."
cd $PROJECT_DIR
conda_run pip install -r requirements.txt -i $PIP_MIRROR --trusted-host pypi.tuna.tsinghua.edu.cn

# 4. 安装 custom_rasterizer
echo "[4/7] 安装 custom_rasterizer CUDA 扩展..."
cd $PROJECT_DIR/hy3dpaint/custom_rasterizer
conda_run pip install -e .
cd $PROJECT_DIR

# 5. 编译 Differentiable Renderer
echo "[5/7] 编译 Differentiable Renderer..."
cd $PROJECT_DIR/hy3dpaint/DifferentiableRenderer
bash compile_mesh_painter.sh
cd $PROJECT_DIR

# 6. 下载 Real-ESRGAN 模型
echo "[6/7] 下载 Real-ESRGAN 预训练模型..."
mkdir -p $PROJECT_DIR/hy3dpaint/ckpt
wget -nc https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P $PROJECT_DIR/hy3dpaint/ckpt

# 7. 验证安装
echo "[7/7] 验证安装..."
conda_run python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

echo "=========================================="
echo "安装完成！"
echo "=========================================="
echo ""
echo "激活环境命令："
echo "  conda activate hunyuan3d"
