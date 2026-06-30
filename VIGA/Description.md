# VIGA 工作逻辑详解

## 一、整体架构：双 Agent 迭代系统

VIGA 采用 **Generator-Verifier 双 Agent 循环架构**，通过"生成→执行→验证→反馈→修改"的迭代流程，实现从图像到 3D 场景的自动重建。

```
┌─────────────────────────────────────────────────────────────────┐
│                      VIGA 双 Agent 系统                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌──────────────────┐         ┌──────────────────┐            │
│   │  Generator Agent  │◄───────►│  Verifier Agent  │            │
│   │  (代码生成器)      │   反馈   │  (验证分析器)     │            │
│   └────────┬─────────┘         └────────┬─────────┘            │
│            │                            │                       │
│            ▼                            ▼                       │
│   ┌─────────────────────────────────────────────────┐           │
│   │                   MCP Tools                      │           │
│   ├─────────────────────────────────────────────────┤           │
│   │ • execute_and_evaluate (Blender 代码执行)       │           │
│   │ • get_better_object (Meshy 3D 资产生成)         │           │
│   │ • initialize_plan (场景规划)                     │           │
│   │ • investigate (场景相机分析)                     │           │
│   │ • set_camera / set_visibility (视角调整)        │           │
│   └─────────────────────────────────────────────────┘           │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 二、Mesh 生成流程（API 调用模型生成）

### 2.1 Text-to-3D 生成

当需要某个 3D 物体时（如"椅子"、"桌子"），Generator 调用 `get_better_object` 工具：

```python
# tools/assets/meshy.py
def get_better_object(object_name, reference_type='text', object_description=...):
    """
    1. 检查缓存 - 如果之前生成过，直接返回
    2. 调用 Meshy API 生成 3D mesh
    3. 下载 .glb 文件到本地
    """
    
    # 调用 Meshy Text-to-3D API
    preview_id = meshy_api.create_text_to_3d_preview(description)
    # 轮询直到生成完成
    preview_task = meshy_api.poll_text_to_3d(preview_id, timeout_sec=900)
    
    # 精细化处理
    refine_id = meshy_api.create_text_to_3d_refine(preview_id)
    refine_task = meshy_api.poll_text_to_3d(refine_id, timeout_sec=1800)
    
    # 下载 .glb 文件
    result_path = meshy_api.download_model_url(file_url, f"{object_name}.glb")
```

### 2.2 Image-to-3D 生成

如果目标图像中有清晰的物体，可以基于图像生成：

```python
# 1. 使用 Landing AI 检测图像中的物体边界框
crop_resp = image_cropper.crop_image_by_text(object_name="car")
bbox = crop_resp['data'][0][0]['bounding_box']

# 2. 裁剪图像
cropped = img.crop((x1, y1, x2, y2))

# 3. 调用 Meshy Image-to-3D API
preview_id = meshy_api.create_image_to_3d_preview(image_path, prompt)
```

### 2.3 Rigging 和 Animation

对于动态场景，需要为 mesh 添加骨骼和动画：

```python
# 1. Rigging - 添加骨骼
rig_task_id = meshy_api.create_rigging_task(model_url)
rigged_model_url = poll_rigging_task(rig_task_id)

# 2. Animation - 生成动画动作
anim_task_id = meshy_api.create_animation_task(
    rig_task_id=rig_task_id,
    action_description="walk"  # 动词：行走、跑步、跳跃等
)
```

### 2.4 生成的 3D 资产流程

```
Text/Image → Meshy API → Preview Generation → Refine → Download .glb
                                            ↓
                                    [可选] Rigging → Animation
                                            ↓
                                    保存到 assets/ 目录
```

---

## 三、场景初始化：SAM + SAM-3D 重建

### 3.1 从单张图像初始化完整场景

当从零开始构建场景时（`reconstruct_full_scene`），系统使用 SAM + SAM-3D：

```python
# tools/sam3d/init.py
def reconstruct_full_scene():
    """
    Step 1: 使用 SAM 检测所有物体
    """
    subprocess.run([
        sam_env_bin, "sam_worker.py",
        "--image", target_image,
        "--out", "all_masks.npy"
    ])
    
    """
    Step 2: 对每个 mask，使用 SAM-3D 进行 3D 重建
    """
    for idx, mask in enumerate(masks):
        subprocess.run([
            sam3d_env_bin, "sam3d_worker.py",
            "--image", target_image,
            "--mask", f"{object_name}.npy",
            "--glb", f"{object_name}.glb",
            "--info", f"{object_name}.json"
        ])
    
    """
    Step 3: 将所有 .glb 导入 Blender
    """
    # 生成 transforms JSON
    transforms = [
        {"glb_path": "chair.glb", "translation": [...], "rotation": [...], "scale": [...]},
        {"glb_path": "table.glb", "translation": [...], "rotation": [...], "scale": [...]},
        ...
    ]
    # 执行 Blender 导入脚本
    subprocess.run([
        blender, "-b", "-P", "glb_import.py", "--", transforms_json, output_blend
    ])
```

### 3.2 SAM-3D 3D 重建流程

```
输入图像 + 物体 Mask
        ↓
   SAM-3D Pipeline
        ↓
   估计深度 + 法向量
        ↓
   重建 3D 点云/mesh
        ↓
   生成 .glb 文件
        ↓
   保存位置信息 (translation, rotation, scale)
```

---

## 四、如何调整 Mesh 形态

### 4.1 在 Blender 中修改 Transform

Generator 通过 `execute_and_evaluate` 工具在 Blender 中执行 Python 代码来修改 mesh：

```python
# 工具参数
{
    "thought": "The table should be moved 0.5m to the right and scaled up by 10%",
    "code_diff": """
-: table.location = (0, 0, 0)
+: table.location = (0.5, 0, 0)
-: table.scale = (1, 1, 1)
+: table.scale = (1.1, 1.1, 1.1)
    """,
    "code": """
import bpy

# Get the table object
table = bpy.data.objects.get('Table')

# Move table 0.5m to the right (+X direction)
table.location = (0.5, 0, 0)

# Scale up by 10%
table.scale = (1.1, 1.1, 1.1)

# Rotate table 45 degrees around Z axis
table.rotation_euler = (0, 0, math.radians(45))
"""
}
```

### 4.2 可用的 Mesh 操作

| 操作类型 | Blender API | 示例 |
|---------|-------------|------|
| **移动** | `obj.location = (x, y, z)` | `table.location = (1.0, 2.0, 0)` |
| **旋转** | `obj.rotation_euler = (x, y, z)` | `table.rotation_euler = (0, 0, math.radians(45))` |
| **缩放** | `obj.scale = (sx, sy, sz)` | `table.scale = (1.5, 1.5, 1.5)` |
| **材质** | `obj.data.materials.append(mat)` | 修改颜色、纹理等 |
| **添加** | `bpy.ops.mesh.primitive_*_add()` | 添加基础几何体 |
| **删除** | `bpy.ops.object.delete()` | 删除不需要的物体 |

### 4.3 复杂 mesh 调整示例

```python
# 修改材质颜色
material = bpy.data.materials.new(name="RedMaterial")
material.diffuse_color = (1.0, 0.0, 0.0)  # 红色
table.data.materials.append(material)

# 添加 UV 映射
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.uv.unwrap()

# 应用特定变换
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
```

---

## 五、如何使用 VLM 调整 3D 布局

### 5.1 Verifier Agent 的视觉分析

Verifier Agent 使用 VLM（GPT-4o/GPT-5）分析渲染结果：

```python
# agents/verifier.py
class VerifierAgent:
    async def run(self, user_message):
        """
        接收 Generator 的执行结果和渲染图像
        调用 VLM 分析当前场景与目标的差异
        """
        # 构建发送给 VLM 的消息
        messages = [
            {"role": "system", "content": verifier_system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": "目标图像描述: ..."},
                {"type": "image_url", "image_url": generated_render},
                {"type": "text", "text": "当前场景渲染: ..."},
            ]}
        ]
        
        # VLM 分析
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages
        )
```

### 5.2 Investigator 工具：多视角验证

Verifier 使用 `investigator` 工具从不同角度检查场景：

```python
# tools/blender/investigator.py
@mcp.tool()
def investigate(operation, object_name=None, direction=None):
    """
    操作类型：
    - focus: 将相机对准特定物体
    - zoom: 拉近/拉远 (in/out)
    - move: 上下左右移动相机 (up/down/left/right)
    """
    if operation == "focus":
        # 生成 Blender 脚本：相机跟踪物体
        script = generate_camera_focus_script(object_name)
    elif operation == "zoom":
        # 球坐标：改变相机与目标距离
        radius = radius * (0.8 if direction == "in" else 1.2)
    elif operation == "move":
        # 球坐标：改变 theta/phi 角
        theta = theta + (0.2 if direction in ["left", "right"] else 0)
```

### 5.3 initialize_viewpoint：批量多视角渲染

```python
@mcp.tool()
def initialize_viewpoint(object_names):
    """
    在物体边界框的四个角生成视角
    返回：4个位置的相机位姿 + 4张渲染图
    """
    # 计算边界框
    bbox = compute_bounding_box(objects)
    
    # 四个角落视角
    positions = [
        (center_x - margin, center_y - margin, center_z + margin),  # 左上
        (center_x + margin, center_y - margin, center_z + margin),  # 右上
        (center_x - margin, center_y + margin, center_z + margin),  # 左下
        (center_x + margin, center_y + margin, center_z + margin),  # 右下
    ]
```

### 5.4 set_visibility：隐藏/显示物体

```python
@mcp.tool()
def set_visibility(show_objects, hide_objects):
    """
    控制物体可见性，用于检查遮挡关系
    """
    for obj_name in hide_objects:
        bpy.data.objects[obj_name].hide_viewport = True
        bpy.data.objects[obj_name].hide_render = True
    
    # 渲染检查遮挡
```

### 5.5 动态场景：set_keyframe

```python
@mcp.tool()
def set_keyframe(frame_number):
    """
    跳转到指定帧，检查动画过程中的物体位置
    """
    scene.frame_set(frame_number)
    # 渲染该帧
```

### 5.6 Verifier 输出格式

```python
# verifier 返回的结构化反馈
{
    "visual_difference": """
    1) Camera: 当前视角被桌子遮挡，建议移动到 (7, -6, 4)
    2) Objects: 缺少台灯物体，需要添加
    3) Layout: 椅子位置偏右 0.3m，需要左移
    4) Environment: 光照强度不足，建议增加到 3.0
    """,
    "edit_suggestion": """
    1. 调用 get_better_object 生成 "desk_lamp"
    2. 修改代码: lamp.location = (2.5, 0, 0)
    3. 修改代码: sun.data.energy = 3.0
    """
}
```

---

## 六、完整迭代流程

```
                    ┌─────────────────────────────────────┐
                    │          1. 初始化阶段                │
                    │  • 加载目标图像 + 文本描述             │
                    │  • SAM 检测物体 / 从缓存加载 mesh      │
                    │  • 生成场景规划 (initialize_plan)      │
                    └──────────────┬────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────┐
│                    2. 迭代循环 (最多 100 轮)                       │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│   │  Generator   │───►│   Blender    │───►│  渲染图像    │       │
│   │  生成代码     │    │   执行代码    │    │  (512x512)   │       │
│   └──────────────┘    └──────────────┘    └──────┬───────┘       │
│                                                  │               │
│                                                  ▼               │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│   │  接收反馈     │◄───│   VLM 分析    │◄───│   Verifier   │       │
│   │  修改代码     │    │   差异检测    │    │   多视角验证  │       │
│   └──────────────┘    └──────────────┘    └──────────────┘       │
│          │                                                      │
│          │ 视觉差异 + 修改建议                                    │
│          └──────────────────────────────────────┘               │
│                                                                   │
│   判断：scene 与 target 匹配？                                   │
│          │                                                       │
│          ├── 是 → 调用 end() 工具，结束                         │
│          │                                                       │
│          └── 否 → 返回 Generator，继续迭代                       │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────────────┐
                    │          3. 输出结果                  │
                    │  • 最终 .blend 文件                  │
                    │  • 渲染结果图像                       │
                    │  • Generator/Verifier 记忆 JSON      │
                    └─────────────────────────────────────┘
```

---

## 七、关键代码执行示例

### 7.1 Blender 代码执行

```python
# tools/blender/exec.py
class Executor:
    def execute(self, code: str):
        # 1. 保存代码到文件
        code_file = f"{self.script_path}/{count}.py"
        with open(code_file, "w") as f:
            f.write(code)
        
        # 2. 执行 Blender
        subprocess.run([
            "blender", "--background", blend_file,
            "--python", wrapper_script, "--", code_file, render_path
        ])
        
        # 3. 返回渲染图像
        return {"status": "success", "output": {"image": images}}
```

### 7.2 场景信息查询

```python
# 获取当前场景状态
scene_info = executor.get_scene_info()
# 返回:
# {
#     "objects": [
#         {"name": "Table", "location": [0,0,0], "scale": [1,1,1]},
#         {"name": "Chair", "location": [1,0,0], "scale": [1,1,1]}
#     ],
#     "lights": [...],
#     "cameras": [...]
# }
```

---

## 八、支持的场景模式

| 模式 | 说明 | 起点 | 目标 |
|------|------|------|------|
| `static_scene` | 静态 3D 场景 | 从 SAM 重建或从零开始 | 匹配目标图像 |
| `dynamic_scene` | 动态 3D 场景 | 已有场景 + 动画描述 | 匹配动态目标 |
| `blenderbench` | 3D 编辑任务 | 初始场景 | 修改后的场景 |
| `blendergym` | 单步编辑 | 初始代码 | 目标渲染 |

---

## 九、依赖组件总结

| 组件 | 用途 | 调用方式 |
|------|------|----------|
| **OpenAI API** | LLM 推理 + VLM 视觉分析 | `gpt-4o` / `gpt-5` |
| **Meshy API** | 3D 资产生成 | Text-to-3D, Image-to-3D, Rigging, Animation |
| **Blender** | 3D 渲染引擎 | Python 脚本执行 |
| **SAM** | 图像物体检测 | 生成物体 mask |
| **SAM-3D** | 单目 3D 重建 | Mask → 3D mesh |
| **Landing AI** | 物体检测 (可选) | 裁剪图像区域 |

---

## 十、快速开始命令

```bash
# 动态场景生成
python runners/dynamic_scene.py \
    --task=artist \
    --model=gpt-5 \
    --generator-tools=tools/blender/exec.py,tools/generator_base.py,tools/initialize_plan.py,tools/sam3d/init.py \
    --prompt-setting=init
```

这将启动完整的双 Agent 迭代流程，从目标图像重建动态 3D 场景。
