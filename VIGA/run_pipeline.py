#!/usr/bin/env python3
"""
VIGA 3D 生成完整Pipeline

从描述开始，自动完成：
1. LLM生成零件树
2. T2I生成零件图
3. Hunyuan3D生成mesh
4. VIGA Agent Loop组装

用法:
    python run_pipeline.py --description "一个简单的桌面台灯"
    python run_pipeline.py --description "一辆玩具汽车" --output-dir output/my_object
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIGA_ROOT = PROJECT_ROOT / "VIGA"
sys.path.insert(0, str(VIGA_ROOT / "pipeline"))
sys.path.insert(0, str(VIGA_ROOT))

from pipeline.main import run_pipeline, PipelineState


def print_banner():
    """打印横幅"""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║              VIGA 3D Generation Pipeline                       ║
║                                                                ║
║  从描述到产品：一站式3D物体生成                                  ║
║                                                                ║
║  流程: 零件树 -> 零件图 -> 3D Mesh -> Blender组装              ║
╚══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_state_summary(state: PipelineState):
    """打印状态摘要"""
    print("\n" + "="*60)
    print("Pipeline 执行完成!")
    print("="*60)
    print(f"输出目录: {state.output_dir}")
    print(f"物体描述: {state.description}")
    print(f"耗时: {state.duration:.1f} 秒")
    print()
    
    # 零件树
    if state.tree_json:
        print(f"[1] 零件树: {state.tree_json}")
    
    # 零件图
    if state.part_images:
        print(f"[2] 零件图: {len(state.part_images)} 张")
    
    # Mesh文件
    if state.part_meshes:
        print(f"[3] 3D Mesh: {len(state.part_meshes)} 个")
        for part_id, path in state.part_meshes.items():
            print(f"    - {part_id}: {path.name}")
    
    # 渲染结果
    renders_dir = state.output_dir / "04_assembly" / "renders"
    if renders_dir.exists():
        render_files = list(renders_dir.glob("**/*.png"))
        if render_files:
            print(f"[4] 最终渲染: {len(render_files)} 张")
            for rf in render_files[:3]:
                print(f"    - {rf.relative_to(state.output_dir)}")
    
    # 错误
    if state.errors:
        print(f"\n错误记录 ({len(state.errors)}):")
        for err in state.errors:
            print(f"    - {err[:100]}...")
    
    print()


def main():
    parser = argparse.ArgumentParser(
        description="VIGA 3D生成完整Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基础用法
  python run_pipeline.py --description "一个简单的桌面台灯"
  
  # 指定输出目录
  python run_pipeline.py -d "一辆玩具汽车" -o output/toy_car
  
  # 使用已有零件树（跳过步骤1）
  python run_pipeline.py --tree-json tree.json -o output/result
  
  # 跳过组装（只生成到mesh）
  python run_pipeline.py -d "一把椅子" --skip-assembly
  
  # 查看帮助
  python run_pipeline.py --help
        """
    )
    
    # 输入选项
    input_group = parser.add_argument_group("输入选项")
    input_group.add_argument("--description", "-d", 
                             help="要生成的物体描述 (如: 一个简单的桌面台灯)")
    input_group.add_argument("--tree-json", "-t",
                             help="已有的零件树JSON文件")
    input_group.add_argument("--mesh-dir", "-M",
                             help="已有的mesh目录 (包含.glb文件)")
    
    # 输出选项
    output_group = parser.add_argument_group("输出选项")
    output_group.add_argument("--output-dir", "-o", default="output/viga_result",
                             help="输出目录 (默认: output/viga_result)")
    output_group.add_argument("--api-key", "-k",
                             help="DeepSeek API Key (可选，默认使用环境变量)")
    
    # 模型选项
    model_group = parser.add_argument_group("模型选项")
    model_group.add_argument("--model", "-m", default="qwen-vl-max",
                            help="VLLM模型 (默认: qwen-vl-max)")
    model_group.add_argument("--max-rounds", "-r", type=int, default=5,
                            help="Agent最大迭代轮数 (默认: 5)")
    
    # GPU选项
    gpu_group = parser.add_argument_group("GPU选项")
    gpu_group.add_argument("--max-gpu", type=int, default=7,
                          help="最大并发GPU数 (默认: 7)")
    
    # 流程控制
    flow_group = parser.add_argument_group("流程控制")
    flow_group.add_argument("--skip-tree", action="store_true",
                           help="跳过零件树生成")
    flow_group.add_argument("--skip-images", action="store_true",
                           help="跳过图片生成")
    flow_group.add_argument("--skip-mesh", action="store_true",
                           help="跳过mesh生成")
    flow_group.add_argument("--skip-assembly", action="store_true",
                           help="跳过组装步骤")
    flow_group.add_argument("--only-assembly", action="store_true",
                           help="只执行组装步骤(需要已有mesh)")
    
    args = parser.parse_args()
    
    # 验证参数
    if not args.description and not args.tree_json and not args.only_assembly:
        parser.error("必须提供 --description 或 --tree-json 或使用 --only-assembly")
    
    # 打印横幅
    print_banner()
    
    # 配置跳过选项
    if args.only_assembly:
        args.skip_tree = True
        args.skip_images = True
        args.skip_mesh = True
    
    # 设置API Key
    api_key = args.api_key
    if not api_key:
        api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    
    # 运行pipeline
    try:
        state = asyncio.run(run_pipeline(
            description=args.description,
            tree_json=args.tree_json,
            mesh_dir=args.mesh_dir,
            output_dir=args.output_dir,
            api_key=api_key,
            max_gpu=args.max_gpu,
            skip_tree=args.skip_tree,
            skip_images=args.skip_images,
            skip_mesh=args.skip_mesh,
            skip_assembly=args.skip_assembly,
        ))
        
        # 打印摘要
        print_state_summary(state)
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\nPipeline 被用户中断")
        return 1
    except Exception as e:
        print(f"\n\nPipeline 执行出错: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
