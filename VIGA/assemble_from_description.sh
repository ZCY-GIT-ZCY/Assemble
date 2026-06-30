#!/bin/bash
# assemble_from_description.sh
# 全自动：从零开始给定 overview 图，生成完整 3D 场景（复用已有 meshes）
#
# 用法:
#   ./assemble_from_description.sh <overview_image> <output_dir>
#   ./assemble_from_description.sh <overview_image> <output_dir> --tree-json <tree.json>
#   ./assemble_from_description.sh <overview_image> <output_dir> --skip-mesh  # 复用已有 meshes
#
# 示例:
#   ./assemble_from_description.sh /path/to/overview.png /path/to/output
#
# 环境变量（可选）:
#   QWEN_API_KEY        - DashScope API Key（默认从环境读取）
#   CUDA_VISIBLE_DEVICES - GPU 设备编号（默认 0）

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VIGA_DIR="${SCRIPT_DIR}"
export VIGA_DIR

OVERVIEW_IMG="$1"
OUTPUT_DIR="$2"

if [ -z "$OVERVIEW_IMG" ] || [ -z "$OUTPUT_DIR" ]; then
    echo "用法: $0 <overview_image> <output_dir> [--tree-json <tree.json>] [--skip-mesh]"
    echo ""
    echo "参数:"
    echo "  overview_image   - 目标物体的 overview 图片路径"
    echo "  output_dir       - 输出目录"
    echo "  --tree-json      - 零件树 JSON 文件路径（可选，自动从 output_dir/01_tree/ 读取）"
    echo "  --skip-mesh      - 跳过 mesh 生成，复用 output_dir/03_meshes/ 下的 GLB 文件"
    exit 1
fi

shift 2

TREE_JSON=""
SKIP_TREE=""
SKIP_IMAGES=""
SKIP_MESH=""
MESH_DIR=""

while [ $# -gt 0 ]; do
    case "$1" in
        --tree-json)
            TREE_JSON="$2"
            shift 2
            ;;
        --skip-mesh)
            SKIP_MESH="--skip-mesh"
            if [ -n "$2" ] && [[ "$2" != --* ]]; then
                MESH_DIR="$2"
                shift
            fi
            shift
            ;;
        --skip-tree)
            SKIP_TREE="--skip-tree"
            shift
            ;;
        --skip-images)
            SKIP_IMAGES="--skip-images"
            shift
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

# 检查 overview 图
if [ ! -f "$OVERVIEW_IMG" ]; then
    echo "错误: overview 图片不存在: $OVERVIEW_IMG"
    exit 1
fi

# 自动查找 tree JSON
if [ -z "$TREE_JSON" ]; then
    if [ -f "$OUTPUT_DIR/01_tree/part_tree.json" ]; then
        TREE_JSON="$OUTPUT_DIR/01_tree/part_tree.json"
        echo "自动找到零件树: $TREE_JSON"
    fi
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 如果没有 tree，自动从 overview 图推断生成
if [ -z "$TREE_JSON" ]; then
    echo "警告: 没有提供零件树，尝试从 overview 图推断..."
    # 这里需要 LLM 来生成 tree，暂时跳过
    echo "错误: 请提供 --tree-json 或确保 $OUTPUT_DIR/01_tree/part_tree.json 存在"
    exit 1
fi

# 收集参数
ARGS="--tree-json $TREE_JSON --output-dir $OUTPUT_DIR --max-rounds 20"
ARGS="$ARGS $SKIP_TREE $SKIP_IMAGES $SKIP_MESH"

# 传入 overview 图作为 target-image-path（给 verifier 对比用）
# 传入 overview 图作为 init-image-path（给 agent 第一轮参考用）
OVERVIEW_DIR="$(dirname "$OVERVIEW_IMG")"
OVERVIEW_BASENAME="$(basename "$OVERVIEW_IMG")"

# 复制 overview 图到 output_dir/02_images（pipeline 会从这里读取）
mkdir -p "$OUTPUT_DIR/02_images"
if [ "$OVERVIEW_IMG" != "$OUTPUT_DIR/02_images/$OVERVIEW_BASENAME" ]; then
    cp "$OVERVIEW_IMG" "$OUTPUT_DIR/02_images/object_overview.png"
fi
OVERVIEW_COPIED="$OUTPUT_DIR/02_images/object_overview.png"

# 如果有 meshes，复制到 03_meshes
if [ -n "$MESH_DIR" ] && [ -d "$MESH_DIR" ]; then
    mkdir -p "$OUTPUT_DIR/03_meshes"
    for f in "$MESH_DIR"/*.glb; do
        [ -f "$f" ] && cp "$f" "$OUTPUT_DIR/03_meshes/"
    done
fi

echo ""
echo "============================================================"
echo "# Assemble from Description"
echo "============================================================"
echo "  Overview:     $OVERVIEW_COPIED"
echo "  Tree JSON:   $TREE_JSON"
echo "  Output:      $OUTPUT_DIR"
echo "  Mesh dir:    ${MESH_DIR:-自动}"
echo ""

# 设置 GPU
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

cd "$VIGA_DIR"
python3 pipeline/main.py \
    --tree-json "$TREE_JSON" \
    --image-dir "$OUTPUT_DIR/02_images" \
    --output-dir "$OUTPUT_DIR" \
    --skip-tree \
    --skip-images \
    --skip-mesh \
    2>&1

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "============================================================"
    echo "# 成功！"
    echo "============================================================"
    echo "  Final blend: $OUTPUT_DIR/04_assembly/scene_assembled.blend"
    RENDERS=$(find "$OUTPUT_DIR/04_assembly/renders" -name "*.png" 2>/dev/null | head -5)
    if [ -n "$RENDERS" ]; then
        echo "  Renders:"
        echo "$RENDERS" | sed 's|^|    |'
    fi
else
    echo ""
    echo "============================================================"
    echo "# 失败 (exit code: $EXIT_CODE)"
    echo "============================================================"
fi

exit $EXIT_CODE
