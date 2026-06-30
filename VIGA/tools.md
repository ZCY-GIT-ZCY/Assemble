# VIGA Agent Tools

This document lists every `@mcp.tool()` exposed under `VIGA/tools/`, grouped by the MCP server (`FastMCP("name")`) that hosts them. For each tool we record: the public name, the arguments an agent may pass, and a one-line description of what the tool does.

> **Note:** A tool is only *callable* by the agent if the orchestrator wires that MCP server into the run and registers its `tool_configs`. The pipeline currently used for 3D assembly (Step 4 of `pipeline/run_e2e.py`) only wires up **Generator-Base + Blender-Executor + Hunyuan3D-Assembly** — those are the "always-available" tools. The other MCP servers are wired in for legacy `blendergym`, `slides`, `sam3d`, `initialize_plan`, `meshy`, and `investigator` modes.

---

## 1. Generator-Base  `VIGA/tools/generator_base.py`

Server name: `generator-base`

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Marks the generator as ready and returns its `tool_configs` (the list of tools the agent is allowed to call from this point on). |
| `end` | _(none)_ | Signals that the generation process is finished. Returns `{"status": "success", "output": {"text": ["END THE PROCESS"]}}` so the orchestrator stops the loop. |

---

## 2. Verifier-Base  `VIGA/tools/verifier_base.py`

Server name: `verifier-base`  (used when the verifier agent is enabled; we currently skip it via `--skip-verifier`)

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Marks the verifier as ready and returns its `tool_configs`. |
| `end` | `visual_difference: str`, `edit_suggestion: str`, `image_paths: str \| None` | Closes verification and emits the verifier's analysis back to the generator. |

---

## 3. Initialize-Plan  `VIGA/tools/initialize_plan.py`

Server name: `initialize-plan-executor`

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Selects the plan style based on `args["mode"]` (`blendergym` / `autopresent` / default `demo`) and returns the matching plan tool config. |
| `initialize_plan` | `overall_description: str`, `detailed_plan: str` | Stores the high-level scene description + step-by-step plan into global state so subsequent rounds can reference it. |

---

## 4. Blender-Executor  `VIGA/tools/blender/exec.py`

Server name: `blender-executor`  (this is the *primary* tool the generator uses to mutate the scene)

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Spins up an `Executor` instance with paths to the Blender binary, the empty-scene template, the render script, output dirs, and (optionally) GPU device list. Returns `tool_configs` describing which `execute_and_evaluate` / `get_scene_info` / `undo_last_step` variants are active. |
| `execute_and_evaluate` | `thought: str`, `code_diff: str`, `code: str`, `script: str`, `full_code: str` | Runs a Blender Python script in headless Blender and returns the rendered image(s). Accepts the script body under `code`, `script`, or `full_code` (Qwen-VL-Max sometimes uses `script`, so all three are aliased). With the current render script, the response also includes the 9 fixed-pose views plus the active-camera render — each annotated with a semantic label (FRONT / RIGHT / BACK / LEFT / TOP / ACTIVE / 4× isometric). |
| `undo_last_step` | _(none)_ | Removes the most recently executed script and its renders, then rolls `current_scene.blend` back to the previous step's saved state. |
| `get_scene_info` | _(none)_ | Lists every object, material, light, and camera currently in the Blender scene (read-only inspection). |

---

## 5. Blender-Investigator  `VIGA/tools/blender/investigator.py`

Server name: `scene-server`  (legacy / alternative mode; not currently wired into the assembly pipeline)

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Creates an `Investigator3D` instance pointing at `verifier_script.py` and the saved scene. Returns its `tool_configs`. |
| `get_scene_info` | _(none)_ | Returns scene summary (objects, materials, lights, cameras). |
| `initialize_viewpoint` | `object_names: list[str]` | Sets up camera viewpoints around the given objects (default: all). Returns camera positions + rendered images. |
| `investigate` | `operation: str`, `object_name: str`, `direction: str` | Dispatch tool: `operation` is one of `focus` / `zoom` / `move`. `focus` needs `object_name`; `zoom` needs `direction ∈ {in, out}`; `move` needs `direction ∈ {up, down, left, right}`. Returns a new rendered image from the updated camera. |
| `set_visibility` | `show_objects: list[str]`, `hide_objects: list[str]` | Hides / shows the named objects and re-renders. |
| `set_keyframe` | `frame_number: int` | Switches the scene to the given frame number and re-renders. |
| `set_camera` | `location: list[3]`, `rotation_euler: list[3]` | Teleports the camera to world `location` with `rotation_euler` (XYZ degrees converted to radians) and re-renders. |
| `reload_scene` | _(none)_ | Reloads the original Blender template (discards any mutations). |

---

## 6. Hunyuan3D-Assembly  `VIGA/tools/assets/hunyuan3d_assembly.py`

Server name: `hunyuan3d-assembly`  (the *only* way for the generator to bring a pre-generated GLB into the Blender scene)

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Records `assets_dir` (where `part_id.glb` files live), `blender_file`, and `blender_save` paths in global state. |
| `import_hunyuan3d_object` | `part_id: str`, `location: list[3] \| None`, `rotation_euler: list[3]`, `scale: float \| list[3] \| None`, `name: str` | Imports `assets_dir/<part_id>.glb` into Blender and applies the transform. **Auto-placement:** if `location` is omitted or `[0,0,0]`, the part is dropped on the next +X grid slot (4 m spacing) so multiple parts sit side-by-side instead of overlapping. The response returns the *world-space* bounding box of the imported part so the agent can chain placements. The GLB hierarchy is also flattened on import — the empty parent is removed and the mesh is renamed to the requested `name` (defaulting to `part_id`), so `bpy.data.objects.get("01")` returns the actual mesh. |

---

## 7. Meshy-Asset  `VIGA/tools/assets/meshy.py`

Server name: `meshy-executor`  (used by legacy `get_asset` mode, not by the assembly pipeline)

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Reads `meshy_api_key`, optional `va_api_key` / `target_image_path` / `assets_dir`, and prepares a `MeshyAPI` + (optional) `ImageCropper`. |
| `get_better_object` | `thought: str`, `object_name: str`, `reference_type: 'text' \| 'image'`, `object_description: str \| None`, `rig_and_animate: bool`, `action_description: str \| None` | Calls Meshy.ai to generate (or fetch cached) a high-quality 3D asset. Text-mode requires `object_description`; image-mode uses the VA-API cropper to isolate the named object from the target image. Optionally rigs + animates the result. Returns the downloaded asset path. |

---

## 8. SAM-Bridge  `VIGA/tools/sam3d/bridge.py`

Server name: `sam-bridge`  (single-object reconstruction; not used by the assembly pipeline)

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Stores SAM3 + SAM3D python binaries, image path, and output dir. |
| `get_better_object` | `object_name: str` | Segments `object_name` from the target image via SAM3 and reconstructs it via SAM3D. Returns the path of the resulting `.glb`. |

---

## 9. SAM-Init  `VIGA/tools/sam3d/init.py`

Server name: `sam-init`  (multi-object reconstruction for a full image; legacy path)

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Stores target image, output dir, SAM + SAM3D config and binaries. |
| `reconstruct_full_scene` | _(none)_ | Runs SAM to detect every object in the target image, calls SAM3D once per object, then imports all the resulting GLBs into Blender and saves `<output>/scene.blend`. |

---

## 10. Slides-Executor  `VIGA/tools/slides/exec.py`

Server name: `slides-executor`  (used by the legacy `autopresent` mode, not 3D assembly)

| Tool | Args | What it does |
|---|---|---|
| `initialize` | `args: dict` | Creates a `SlidesExecutor` from `resource_dir` and `output_dir`. |
| `execute_and_evaluate` | `thought: str`, `code_diff: str`, `code: str` | Runs Python code that produces a `.pptx` slide and renders it back as an image. (`thought` and `code_diff` are accepted for API parity but unused.) |

---

## 11. Assembly agent 能力评估（已 vs. 想要）

下表对照用户提出的需求与现有 assembly agent 实际能调用的 5 个 tool (`get_scene_info`, `import_hunyuan3d_object`, `execute_and_evaluate`, `undo_last_step`, `end`)。结论：除了 scale / rotation 还有部分兜底外，其余都缺。

| # | 需求 | 现有直接满足？ | 备注 / 缺口 |
|---|---|---|---|
| 1 | 点-点 / 线-线 / 面-面吸附（snap） | ❌ 不满足 | 无专用 snap tool；只能靠 agent 在 `execute_and_evaluate` 里手写 `bpy.ops.transform.snap` / `ToolSettings.use_snap_*`，不可靠且消耗 token。 |
| 2 | 距离测量 | ❌ 不满足 | `get_scene_info` 只给 bbox / object 列表，不返回两物体间的距离；agent 只能手写 Python 算 vector 长度。 |
| 3 | mesh 放缩 | ⚠️ 部分满足 | `import_hunyuan3d_object` 有 `scale` 参数（导入时可设）；**已导入的 mesh** 只能靠 `execute_and_evaluate` 手写 `obj.scale = ...`。 |
| 4 | mesh 旋转 | ⚠️ 部分满足 | `import_hunyuan3d_object` 有 `rotation_euler`（导入时可设）；**已导入的 mesh** 只能靠 `execute_and_evaluate` 手写。 |
| 5 | 距离测量 | ❌ 不满足 | 与 #2 重复，结论相同。 |
| 6 | 按修正意见重新生成某 mesh 的设计图并生成新 mesh | ❌ 不满足 | 现有 tool 没有 image generation / mesh regeneration 能力。需要新加 image→mesh 的工具（可能调用 Hunyuan3D / Meshy / 内部微调过的生成模型），并和 verifier 反馈回路打通。 |

### 📌 待办（Pending tools）

下面 6 个能力目前都不满足（#2 和 #5 实际是同一个），暂记为待定。等用户确认再实现：

- [ ] **TODO-P1** 点-点 / 线-线 / 面-面 吸附 tool（snap）。建议加入 `hunyuan3d-assembly` server，例如：
  - `snap_objects(object_a, snap_type_a, object_b, snap_type_b, axis: 'XYZ'|'X'|'Y'|'Z', offset)` — 把 A 的指定元素（vertex / edge midpoint / face center / bbox corner）对齐到 B 的对应元素。
- [ ] **TODO-P2** 距离测量 tool。建议加入 `hunyuan3d-assembly` server，例如：
  - `measure_distance(object_a, point_a, object_b, point_b)` — 返回两点欧氏距离。
  - `measure_bbox_gap(object_a, object_b, axis)` — 返回两 bbox 沿指定轴的最小间距。
- [ ] **TODO-P3** mesh 放缩 tool（覆盖已导入 mesh）。建议加入 `hunyuan3d-assembly` server，例如：
  - `scale_object(object_name, scale, pivot='center'|'origin')`
- [ ] **TODO-P4** mesh 旋转 tool（覆盖已导入 mesh）。建议加入 `hunyuan3d-assembly` server，例如：
  - `rotate_object(object_name, rotation_euler, pivot='center'|'origin')`
- [ ] **TODO-P5** = TODO-P2，重复条目，合并到 TODO-P2。
- [ ] **TODO-P6** 在修正意见条件下重新生成某个 mesh 的设计图 + 新 mesh。建议：
  - 先把 verifier/用户修正意见写回 part tree JSON 的 `feedback` 字段；
  - 新加 `regenerate_part(part_id, feedback, reference_image=None)` tool，调用 image generation（Qwen-VL / Hunyuan3D / Meshy）→ 出新 `assets_dir/<part_id>.glb` → 重 `import_hunyuan3d_object(part_id=...)`，无需 agent 自己协调多步。

---

## Quick reference: tools the assembly agent actually uses

In the current `pipeline/run_e2e.py → Step 4` flow, the generator agent is wired up with exactly **5 tools**:

1. `get_scene_info` (from `blender-executor`) — inspect current scene state
2. `import_hunyuan3d_object` (from `hunyuan3d-assembly`) — bring a GLB part into Blender
3. `execute_and_evaluate` (from `blender-executor`) — run arbitrary Blender Python + receive rendered images
4. `undo_last_step` (from `blender-executor`) — roll back the last mutation
5. `end` (from `generator-base`) — terminate the loop

The verifier (`verifier-base`) is currently bypassed via `--skip-verifier`; its rendered image goes straight back to the generator.
