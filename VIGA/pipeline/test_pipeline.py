#!/usr/bin/env python3
"""
完整Pipeline测试脚本

测试从描述到最终产品的完整流程：
1. 生成零件树
2. 生成零件图
3. 生成3D Mesh
4. VIGA Agent Loop组装
"""

import asyncio
import os
import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIGA_ROOT = PROJECT_ROOT / "VIGA"
sys.path.insert(0, str(VIGA_ROOT / "pipeline"))
sys.path.insert(0, str(VIGA_ROOT))

from pipeline.main import run_pipeline


async def test_full_pipeline():
    """测试完整流程"""
    
    test_cases = [
        {
            "description": "一个简单的桌面台灯",
            "output_dir": "output/test_lamp_full",
            "max_rounds": 3,  # 限制轮数加快测试
        },
        # 可以添加更多测试用例
        # {
        #     "description": "一辆玩具汽车",
        #     "output_dir": "output/test_car_full",
        # },
    ]
    
    for i, test in enumerate(test_cases, 1):
        print("\n" + "="*70)
        print(f"测试 {i}/{len(test_cases)}: {test['description']}")
        print("="*70)
        
        try:
            state = await run_pipeline(
                description=test["description"],
                output_dir=test["output_dir"],
                skip_tree=False,
                skip_images=False,
                skip_mesh=False,
                skip_assembly=False,
            )
            
            print(f"\n结果摘要:")
            print(f"  零件树: {state.tree_json}")
            print(f"  零件图: {len(state.part_images)} 张")
            print(f"  Mesh文件: {len(state.part_meshes)} 个")
            print(f"  耗时: {state.duration:.1f} 秒")
            
            if state.errors:
                print(f"  错误: {state.errors}")
            
            # 检查最终渲染结果
            renders_dir = Path(test["output_dir"]) / "04_assembly" / "renders"
            if renders_dir.exists():
                render_files = list(renders_dir.glob("**/*.png"))
                print(f"  渲染结果: {len(render_files)} 张")
                for rf in render_files[:3]:
                    print(f"    - {rf}")
                    
        except Exception as e:
            print(f"\n测试失败: {e}")
            import traceback
            traceback.print_exc()


async def test_partial_pipeline():
    """测试部分流程（跳过生成步骤，使用已有数据）"""
    
    print("\n" + "="*70)
    print("测试部分流程（使用已有的台灯数据）")
    print("="*70)
    
    # 使用之前生成的数据
    existing_dir = "output/test_lamp"
    
    if not Path(existing_dir).exists():
        print(f"跳过：{existing_dir} 不存在")
        return
    
    # 检查必要的数据
    tree_json = Path(existing_dir) / "01_tree" / "part_tree.json"
    mesh_dir = Path(existing_dir) / "03_meshes"
    
    if not tree_json.exists():
        print(f"跳过：零件树不存在")
        return
    
    mesh_files = list(mesh_dir.glob("*.glb")) if mesh_dir.exists() else []
    if not mesh_files:
        print(f"跳过：Mesh文件不存在")
        return
    
    print(f"使用已有数据:")
    print(f"  零件树: {tree_json}")
    print(f"  Mesh文件: {len(mesh_files)} 个")
    
    try:
        state = await run_pipeline(
            description=None,
            tree_json=str(tree_json),
            output_dir="output/test_lamp_assembly",
            skip_tree=True,
            skip_images=True,
            skip_mesh=True,
            skip_assembly=False,
        )
        
        print(f"\n结果摘要:")
        print(f"  耗时: {state.duration:.1f} 秒")
        
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Pipeline测试脚本")
    parser.add_argument("--test", choices=["full", "partial", "all"], default="all",
                        help="测试类型: full=完整流程, partial=使用已有数据, all=全部测试")
    parser.add_argument("--description", "-d", default="一个简单的桌面台灯",
                        help="测试用的物体描述")
    parser.add_argument("--output", "-o", default="output/test_lamp_full",
                        help="输出目录")
    parser.add_argument("--skip-assembly", action="store_true",
                        help="跳过组装步骤")
    
    args = parser.parse_args()
    
    if args.test == "partial":
        asyncio.run(test_partial_pipeline())
    elif args.test == "full":
        asyncio.run(run_pipeline(
            description=args.description,
            output_dir=args.output,
            skip_assembly=args.skip_assembly,
        ))
    else:  # all
        # 先运行部分测试
        asyncio.run(test_partial_pipeline())


if __name__ == "__main__":
    main()
