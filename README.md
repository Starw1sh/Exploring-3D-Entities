# E3E World

这个仓库是 E3E: Exploring 3D Entities 项目的 3D 世界部分。它的职责是读取一个隐藏的 3D 物体，把物体放进统一坐标系中，然后只通过两个工具向 agent 暴露有限观测：

- `photo(azimuth_deg, elevation_deg)`：从指定球面视角拍一张图片，返回图片路径。
- `raycast(azimuth_deg, elevation_deg)`：从指定球面视角向物体中心打一条射线，返回几何命中信息。

agent 不应该直接访问 mesh 文件、真实类别、顶点、面片或文件路径。真实类别和数据路径只用于评测代码记录 ground truth。

当前版本只面向 ModelNet10 数据集，不再考虑 ShapeNetCore 或 ShapeNet Part。ModelNet10 的数据格式是 `.off` mesh 文件。

## 项目目标

这个仓库服务于一个主动探索评测任务：

1. 系统随机选择一个 ModelNet10 物体作为隐藏实体。
2. 物体被归一化到以 `(0, 0, 0)` 为中心、尺度约在 `[-1, 1]^3` 内的坐标系。
3. agent 只能调用 `photo` 和 `raycast` 获取信息。
4. agent 根据有限观测推断物体类别。
5. 评测系统比较不同工具权限、不同 agent 或不同策略的分类表现。

ModelNet10 类别如下：

```text
bathtub, bed, chair, desk, dresser, monitor, night_stand, sofa, table, toilet
```

## 坐标与工具约定

两个工具都使用同一套球面视角参数：

- `azimuth_deg`：水平角度，范围 `[-180, 180]`。
- `elevation_deg`：俯仰角度，范围 `[-75, 75]`。
- 默认球面半径为 `2.5`。
- 相机或射线源位于球面上，并始终朝向原点 `(0, 0, 0)`。

角度含义：

```text
azimuth = 0      从 +x 方向看向原点
azimuth = 90     从 +y 方向看向原点
azimuth = 180    从 -x 方向看向原点
azimuth = -90    从 -y 方向看向原点
elevation > 0    从上方看
elevation < 0    从下方看
```

`raycast` 返回示例：

```json
{
  "type": "raycast",
  "azimuth_deg": 45.0,
  "elevation_deg": 30.0,
  "radius": 2.5,
  "origin": [1.530931, 1.530931, 1.25],
  "direction": [-0.612372, -0.612372, -0.5],
  "hit": true,
  "distance": 1.731112,
  "point": [0.470846, 0.470846, 0.384444],
  "normal": [0.64455, 0.745451, -0.169877],
  "cost": 0.1
}
```

`photo` 返回示例：

```json
{
  "type": "photo",
  "azimuth_deg": 0.0,
  "elevation_deg": 20.0,
  "radius": 2.5,
  "image_path": "outputs/images/chair_0890_photo_0000_az+000_el+020.png",
  "cost": 1.0
}
```

注意：`raycast` 允许返回 `hit=false`。例如桌子、椅子等中空结构中，朝向物体中心的射线可能穿过空隙，这属于合理观测，不是程序错误。

## 数据准备

当前代码推荐把 ModelNet10 解压在仓库同级目录：

```text
project-root/
  e3e/
  ModelNet10/
    bathtub/
      train/
      test/
    bed/
      train/
      test/
    chair/
      train/
      test/
    ...
```

ModelNet10 每个类别下都有 `train` 和 `test` 两个 split，每个样本是一个 `.off` 文件，例如：

```text
ModelNet10/chair/test/chair_0890.off
```

如果数据目录不在 `../ModelNet10`，运行脚本时需要把 `--root` 改成实际路径，或者设置环境变量 `MODELNET10_ROOT`。仓库不会把数据集绝对路径写入 manifest。

## 跨平台与路径约定

这个仓库可以在 Windows、macOS 和 Linux 上运行。当前代码只依赖 Python 标准库、`numpy` 和 `Pillow`，没有 macOS 专用 API，也不依赖 OpenGL、Blender 或 pyrender。

路径约定如下：

- manifest 中的 `data_path` 永远是相对 `ModelNet10` 根目录的路径，例如 `chair/test/chair_0890.off`。
- `photo` 默认返回相对输出路径，例如 `outputs/images/chair_0890_photo_0000_az+000_el+020.png`。
- 脚本通过 `--root` 或 `MODELNET10_ROOT` 找到本机数据目录。
- 代码内部使用 `pathlib.Path` 处理路径，因此 manifest 里的 `/` 分隔符在 Windows 上也可以正常解析。

Windows PowerShell 示例：

```powershell
cd e3e
python scripts/build_manifest.py --root ..\ModelNet10 --split test --output outputs\manifests\modelnet10_test_manifest.jsonl
python scripts/smoke_test_world.py --manifest outputs\manifests\modelnet10_test_manifest.jsonl --root ..\ModelNet10 --output-dir outputs\images
```

也可以先设置环境变量，后续 smoke/debug 命令就不用重复传 `--root`：

```powershell
$env:MODELNET10_ROOT = "..\ModelNet10"
python scripts/smoke_test_world.py --manifest outputs\manifests\modelnet10_test_manifest.jsonl --output-dir outputs\images
```

如果你要测试 Qwen 3.7 Plus，可以把 API Key、模型名和 OpenAI 兼容地址一起传给实验脚本：

```powershell
conda activate e3e
$env:OPENAI_API_KEY = "你的API_Key"
$env:QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
$env:MODELNET10_ROOT = "..\ModelNet10"
python scripts\run_experiment.py --dataset $env:MODELNET10_ROOT --models qwen3.7-plus --settings A3 --samples-per-class 1 --budget 3 --output results\qwen_smoke.json
```

如果你的兼容服务直接使用 `OPENAI_BASE_URL`，也可以不设置 `QWEN_BASE_URL`；代码会优先读取 `QWEN_BASE_URL`，然后回退到 `OPENAI_BASE_URL`。

## 仓库结构

```text
e3e/
  README.md
  pyproject.toml
  .gitignore
  scripts/
    build_manifest.py
    smoke_test_world.py
    debug_modelnet_world.py
  src/
    e3e_world/
      __init__.py
      camera.py
      data.py
      geometry.py
      render.py
      tools.py
      world.py
  tests/
    test_world.py
  outputs/
    images/
    debug_images/
    manifests/
    smoke_history.json
    modelnet_debug_report.json
  results/
    *.json
    *.csv
```

## results 目录结构与内容

`results/` 用于保存实验原始结果（JSON）和后处理统计表（CSV）。当前目录中常见文件如下：

```text
results/
  deepseek_smoke.json
  deepseek_smoke.csv

  qwen_smoke.json
  qwen_smoke.csv

  qwen_a0_1perclass.json
  qwen_a0_1perclass.csv
  qwen_a0_10perclass.json
  qwen_a0_10perclass.csv

  qwen_a1_10perclass.json
  qwen_a1_10perclass.csv
  qwen_a1_10perclass_budget2.json
  qwen_a1_10perclass_budget2.csv
  qwen_a1_10perclass_budget5.json
  qwen_a1_10perclass_budget5.csv

  qwen_a2_1perclass.json
  qwen_a2_1perclass.csv
  qwen_a2_1perclass_budget5.json
  qwen_a2_1perclass_budget5_1.json
  qwen_a2_1perclass_budget5_1.csv
  qwen_a2_1perclass_budget5_2.json
  qwen_a2_1perclass_budget5_2.csv
  qwen_a2_1perclass_budget5_3.json
  qwen_a2_1perclass_budget5_3.csv
  qwen_a2_1perclass_budget5_4.json
  qwen_a2_1perclass_budget5_4.csv
  qwen_a2_1perclass_budget5_5.json
  qwen_a2_1perclass_budget5_5.csv
  qwen_a2_1perclass_budget5_sum.csv
  qwen_a2_1perclass_budget5_mean.csv

  qwen_a3_1perclass.json
  qwen_a3_1perclass.csv
  qwen_a3_10perclass_budget5.json
  qwen_a3_10perclass_budget5.csv
```

内容说明：

- `*.json`：实验原始输出，包含 model/setting 的 summary、per_class、episodes 详情，以及每步工具调用和 LLM 响应。
- `*_smoke.*`：小规模 smoke test 结果，用于快速验证流程。
- `*_budget*.json`：固定预算实验结果（例如 `budget5`）。
- `*_1` 到 `*_5`：多次重复实验（不同随机采样或不同运行批次）的结果文件。
- `*_sum.csv`：将多次混淆矩阵按元素求和后的结果。
- `*_mean.csv`：将多次混淆矩阵按元素取平均后的结果。
- 其他 `*.csv`：由 `scripts/export_confusion_csv.py` 从对应 JSON 导出的混淆矩阵概率表（行是真实类别，列是预测类别）。

### 根目录文件

`README.md`

当前说明文档，解释仓库用途、文件结构、验证结果和使用方式。

`pyproject.toml`

Python 项目配置。当前运行依赖是：

- `numpy`
- `Pillow`

代码不依赖 OpenGL、Blender 或 pyrender。`photo` 使用 CPU 简易渲染器，`raycast` 使用 NumPy 实现三角面求交。

`.gitignore`

忽略 Python cache、虚拟环境和输出目录，例如 `outputs/images/`、`outputs/debug_images/`、`outputs/manifests/`。

### scripts/

`scripts/build_manifest.py`

扫描 ModelNet10 数据目录，生成 JSONL manifest。manifest 是后续 world 和评测脚本读取数据的入口。

常用命令：

```bash
python3 scripts/build_manifest.py \
  --root ../ModelNet10 \
  --split test \
  --output outputs/manifests/modelnet10_test_manifest.jsonl
```

支持参数：

- `--root`：ModelNet10 根目录。
- `--split`：`train`、`test` 或 `all`。
- `--class-name`：可重复指定，只构建某几个类别。
- `--limit-per-class`：每个类别最多取多少个样本，适合快速调试。
- `--output`：输出 JSONL 文件路径。

manifest 每行格式如下：

```json
{
  "class_name": "chair",
  "model_id": "chair_0890",
  "split": "test",
  "data_path": "chair/test/chair_0890.off",
  "data_type": "mesh_off"
}
```

这里的 `data_path` 是相对 `ModelNet10` 根目录的路径，不是绝对路径。运行 `smoke_test_world.py`、`debug_modelnet_world.py` 或直接调用 `ModelNetWorld.from_record(...)` 时，需要额外提供本机的 ModelNet10 根目录。

`scripts/smoke_test_world.py`

对 manifest 中的一个样本做最小闭环测试：

- 加载一个 OFF mesh。
- 创建 `ModelNetWorld`。
- 渲染 3 张固定视角图片。
- 执行 3 个固定角度 raycast。
- 把私有 metadata 和观测结果写入 `outputs/smoke_history.json`。

常用命令：

```bash
python3 scripts/smoke_test_world.py \
  --manifest outputs/manifests/modelnet10_test_manifest.jsonl \
  --root ../ModelNet10 \
  --output-dir outputs/images \
  --history-output outputs/smoke_history.json
```

也可以指定类别：

```bash
python3 scripts/smoke_test_world.py \
  --manifest outputs/manifests/modelnet10_test_manifest.jsonl \
  --root ../ModelNet10 \
  --class-name chair \
  --output-dir outputs/images
```

`scripts/debug_modelnet_world.py`

更系统的 per-class 调试脚本。它会对 manifest 中每个类别取第一个样本，执行：

- 4 个固定视角 `photo`。
- 8 个固定角度 `raycast`。
- 图片非空检查。
- raycast 命中统计。
- 写入 `outputs/modelnet_debug_report.json`。

常用命令：

```bash
python3 scripts/debug_modelnet_world.py \
  --manifest outputs/manifests/modelnet10_test_manifest.jsonl \
  --root ../ModelNet10 \
  --output-dir outputs/debug_images \
  --report outputs/modelnet_debug_report.json
```

这个脚本适合在修改 renderer、角度约定、mesh loader 或 raycast 后快速检查所有类别是否仍然能正常观测。

### src/e3e_world/

`src/e3e_world/__init__.py`

包导出入口，导出当前主要对象：

- `MODELNET10_CLASSES`
- `ModelRecord`
- `ModelNetWorld`
- `SurfaceMesh`
- `load_manifest`

`src/e3e_world/data.py`

ModelNet10 数据和 manifest 逻辑。

主要内容：

- `MODELNET10_CLASSES`：ModelNet10 的 10 个类别名。
- `ModelRecord`：manifest 中单个样本的结构。
- `discover_classes(root)`：从 ModelNet10 根目录发现类别。
- `iter_modelnet10_records(...)`：遍历 `train`、`test` 或 `all` split 中的 `.off` 文件。
- `write_manifest(...)`：写 JSONL manifest。
- `load_manifest(...)`：读取 JSONL manifest。

`src/e3e_world/camera.py`

球面相机和射线几何。

主要内容：

- 检查 `azimuth_deg` 和 `elevation_deg` 是否在允许范围内。
- 把球面角度转换为三维源点 `origin`。
- 计算朝向原点的中心射线 `direction`。
- 计算渲染用 camera frame：`forward`、`right`、`up`。

`src/e3e_world/geometry.py`

OFF mesh 加载和归一化。

主要内容：

- `read_off(path)`：读取 OFF 文件。
- 自动跳过注释和空行。
- 将多边形面用 fan triangulation 转成三角面。
- 检查面索引是否越界。
- `SurfaceMesh.from_off(...)`：构建 mesh surface。
- `SurfaceMesh.normalized()`：按 bounding box 中心和平移缩放，把物体放进统一坐标系。
- `compute_face_normals(...)`：计算三角面法线。

`src/e3e_world/render.py`

CPU mesh 渲染器。

主要内容：

- `render_mesh_photo(...)`：把归一化 mesh 从指定视角渲染成 PNG。
- 使用正交投影。
- 使用 painter's algorithm 按深度绘制三角形。
- 使用简单光照和颜色，让图片能表达大致轮廓和表面朝向。

这个 renderer 的目标是稳定、无外部图形依赖、方便 smoke test。它不是高保真渲染器。如果后续实验需要更真实的视觉输入，可以把这里替换成 Blender 或 pyrender，但 tool API 不需要改。

`src/e3e_world/world.py`

agent-facing 的 3D world。

主要内容：

- `ModelNetWorld.from_record(...)`：从 manifest 记录加载一个隐藏物体。
- `private_metadata()`：返回真实类别、model id、split、source path。这个只给评测代码，不给 agent。
- `photo(...)`：执行图片渲染，返回 JSON observation。
- `raycast(...)`：执行射线求交，返回 JSON observation。
- `_raycast_mesh(...)`：NumPy 实现的 Moller-Trumbore 三角面求交。

`src/e3e_world/tools.py`

简单的 agent 工具调用封装。

主要内容：

- `SETTING_TOOLS`：定义 A0/A1/A2/A3 工具权限。
- `ExplorationEpisode`：管理一个探索 episode 的工具权限、预算和 history。

当前设置：

```text
A0: 不允许工具
A1: 只允许 photo
A2: 只允许 raycast
A3: 允许 photo 和 raycast
```

### tests/

`tests/test_world.py`

单元测试文件，覆盖：

- 球面角度到三维坐标的转换。
- 中心射线是否指向原点。
- OFF loader 是否能把 quad 面三角化。
- mesh 是否能归一化到单位尺度。
- `ModelNetWorld.raycast` 和 `ModelNetWorld.photo` 是否能对 synthetic cube 正常工作。
- 临时 ModelNet10 风格目录是否能被 manifest scanner 正确扫描。

### outputs/

`outputs/` 是运行脚本产生的结果目录，通常不需要提交。

当前常见输出：

- `outputs/manifests/modelnet10_test_manifest.jsonl`
- `outputs/manifests/modelnet10_all_manifest.jsonl`
- `outputs/images/*.png`
- `outputs/debug_images/<class>/*.png`
- `outputs/smoke_history.json`
- `outputs/modelnet_debug_report.json`

## 使用流程

### 1. 进入仓库

```bash
cd e3e
```

### 2. 确认数据目录

推荐数据在仓库同级目录：

```text
project-root/ModelNet10
```

也就是从 `e3e/` 看，路径是：

```text
../ModelNet10
```

### 3. 生成 test split manifest

```bash
python3 scripts/build_manifest.py \
  --root ../ModelNet10 \
  --split test \
  --output outputs/manifests/modelnet10_test_manifest.jsonl
```

预期结果：

```text
wrote 908 records to outputs/manifests/modelnet10_test_manifest.jsonl
bathtub/test: 50
bed/test: 100
chair/test: 100
desk/test: 86
dresser/test: 86
monitor/test: 100
night_stand/test: 86
sofa/test: 100
table/test: 100
toilet/test: 100
```

### 4. 运行单样本 smoke test

```bash
python3 scripts/smoke_test_world.py \
  --manifest outputs/manifests/modelnet10_test_manifest.jsonl \
  --root ../ModelNet10 \
  --output-dir outputs/images \
  --history-output outputs/smoke_history.json
```

这会生成若干 PNG，并打印 observation JSON。可以用它确认：

- manifest 能被读取。
- OFF mesh 能被加载。
- 归一化没有出错。
- `photo` 能生成图片。
- `raycast` 能返回结构正确的 JSON。

### 5. 运行每类调试

```bash
python3 scripts/debug_modelnet_world.py \
  --manifest outputs/manifests/modelnet10_test_manifest.jsonl \
  --root ../ModelNet10 \
  --output-dir outputs/debug_images \
  --report outputs/modelnet_debug_report.json
```

预期输出：

```json
{
  "ok": true,
  "classes": [
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet"
  ]
}
```

### 6. 运行单元测试

```bash
python3 -m unittest discover -s tests
```

预期输出：

```text
Ran 6 tests ... OK
```

## 已完成的验证

代码写完后做过以下验证。

### 验证 1：单元测试

命令：

```bash
python3 -m unittest discover -s tests
```

结果：

```text
Ran 6 tests in 0.008s
OK
```

说明：

- 相机角度约定正确。
- 中心射线方向正确。
- OFF parser 能读取和三角化测试 mesh。
- mesh 归一化逻辑正确。
- synthetic cube 上的 `raycast` 和 `photo` 能正常工作。
- ModelNet10 风格目录扫描逻辑正确。

### 验证 2：Python 语法编译

命令：

```bash
PYTHONPYCACHEPREFIX=.pycache_compile python3 -m compileall -q src scripts tests
```

结果：命令成功退出，没有输出错误。

说明：

- `src/`、`scripts/`、`tests/` 下 Python 文件都能被解释器正常编译。
- 使用 `PYTHONPYCACHEPREFIX=.pycache_compile` 可以把编译缓存写到仓库内的相对目录，避免依赖某个操作系统的临时目录。

### 验证 3：生成 test manifest

命令：

```bash
python3 scripts/build_manifest.py \
  --root ../ModelNet10 \
  --split test \
  --output outputs/manifests/modelnet10_test_manifest.jsonl
```

结果：

```text
wrote 908 records to outputs/manifests/modelnet10_test_manifest.jsonl
bathtub/test: 50
bed/test: 100
chair/test: 100
desk/test: 86
dresser/test: 86
monitor/test: 100
night_stand/test: 86
sofa/test: 100
table/test: 100
toilet/test: 100
```

说明：

- ModelNet10 test split 被正确扫描。
- 10 个类别都存在。
- 每类样本数符合本地数据目录。

### 验证 4：单样本 smoke test

命令：

```bash
python3 scripts/smoke_test_world.py \
  --manifest outputs/manifests/modelnet10_test_manifest.jsonl \
  --root ../ModelNet10 \
  --output-dir outputs/images \
  --history-output outputs/smoke_history.json \
  --class-name chair \
  --image-size 256
```

结果：

- 生成了 3 张 chair 样本图片。
- `outputs/smoke_history.json` 中记录了 3 次 `photo` 和 3 次 `raycast`。
- 示例样本为 `chair_0890`。
- 其中部分中心射线 `hit=false`，`raycast(45, 30)` 命中并返回了 point、normal 和 distance。

说明：

- 对真实 ModelNet10 OFF 文件，world 能完成完整工具调用。
- `hit=false` 是正常情况，尤其是椅子、桌子这类有空隙的物体。
- 返回 JSON 结构符合 agent tool 约定。

### 验证 5：每类 debug test

命令：

```bash
python3 scripts/debug_modelnet_world.py \
  --manifest outputs/manifests/modelnet10_test_manifest.jsonl \
  --root ../ModelNet10 \
  --output-dir outputs/debug_images \
  --report outputs/modelnet_debug_report.json \
  --image-size 256
```

结果：

```json
{
  "ok": true,
  "classes": [
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet"
  ]
}
```

详细结果：

```text
bathtub:    4 photos, 8 raycasts, 8 hits
bed:        4 photos, 8 raycasts, 6 hits
chair:      4 photos, 8 raycasts, 4 hits
desk:       4 photos, 8 raycasts, 8 hits
dresser:    4 photos, 8 raycasts, 8 hits
monitor:    4 photos, 8 raycasts, 8 hits
night_stand:4 photos, 8 raycasts, 4 hits
sofa:       4 photos, 8 raycasts, 8 hits
table:      4 photos, 8 raycasts, 3 hits
toilet:     4 photos, 8 raycasts, 8 hits
```

说明：

- 每个类别至少一个样本可以正常加载、渲染和 raycast。
- 每张 debug 图片都通过了非空检查。
- 不同类别 raycast 命中率不同，这反映了几何结构差异，不是错误。
- `table`、`chair`、`night_stand` 的中心附近容易有空隙，因此固定角度 raycast miss 较多。

### 验证 6：生成 all split manifest

命令：

```bash
python3 scripts/build_manifest.py \
  --root ../ModelNet10 \
  --split all \
  --output outputs/manifests/modelnet10_all_manifest.jsonl
```

结果：

```text
wrote 4899 records to outputs/manifests/modelnet10_all_manifest.jsonl
```

说明：

- 本地 ModelNet10 的 train 和 test split 全部能被扫描。
- 总样本数为 4899。

### 验证 7：全量 OFF 加载检查

执行过一个全量加载检查，逐个读取 `modelnet10_all_manifest.jsonl` 中的 4899 个 OFF 文件，并执行：

- OFF 解析。
- 多边形三角化。
- face index 检查。
- mesh 归一化。
- face normal 计算。

结果：

```text
loaded 4899 ModelNet10 OFF meshes
```

说明：

- 当前 OFF parser 覆盖了本地全部 ModelNet10 文件。
- 没有发现空 mesh、越界 face index 或无法归一化的样本。

### 验证 8：旧数据引用检查

命令：

```bash
rg -n "ShapeNet|ShapeRecord|ShapeNetWorld|pointcloud|shapenet|SurfacePointCloud|iter_shape|mesh_obj" src scripts tests pyproject.toml
```

结果：没有匹配项。

说明：

- 当前源码、脚本、测试和项目配置已经切换到 ModelNet10-only。
- 早期 ShapeNet/点云代码路径没有残留在当前执行逻辑中。

## 使用时要注意什么

1. agent 不应访问 `data_path`、`class_name` 或 `private_metadata()`。

这些字段只给评测系统使用。agent 只能看到 `photo` 和 `raycast` 返回的 observation。

2. `raycast` 的 `hit=false` 是合法观测。

由于 raycast 总是从球面视角向原点打一条中心射线，中空物体或非中心实体结构可能 miss。不要把 miss 当作程序错误。

3. 当前 `photo` 是 CPU 简易渲染，不是高保真照片。

它适合第一阶段工具开发、主动探索流程验证、prompt 和 agent loop 调试。如果实验需要更真实的视觉信息，可以替换 `render.py`，但建议保持 `photo` 的输出 JSON 不变。

4. 当前分类空间是 ModelNet10。

prompt 和评测代码中的 allowed classes 应改为：

```text
bathtub, bed, chair, desk, dresser, monitor, night_stand, sofa, table, toilet
```

不要继续使用旧的 ShapeNet 类别列表。

5. 正式实验前确认使用 ModelNet10 manifest。

`outputs/` 是运行产物目录。正式实验前建议明确使用下面这个 manifest：

```text
outputs/manifests/modelnet10_test_manifest.jsonl
```

当前仓库已经清理了早期 ShapeNet manifest 和旧图片；后续如果手动复制过其他输出文件，仍然要确认 `data_type` 是 `mesh_off`。

6. 如果修改了 geometry、camera、render 或 world，建议按顺序重跑：

```bash
python3 -m unittest discover -s tests

python3 scripts/build_manifest.py \
  --root ../ModelNet10 \
  --split test \
  --output outputs/manifests/modelnet10_test_manifest.jsonl

python3 scripts/debug_modelnet_world.py \
  --manifest outputs/manifests/modelnet10_test_manifest.jsonl \
  --root ../ModelNet10 \
  --output-dir outputs/debug_images \
  --report outputs/modelnet_debug_report.json
```

如果这三步都通过，通常说明基础工具链没有明显回归。

## 最小 Python 使用示例

```python
from pathlib import Path

from e3e_world.data import load_manifest
from e3e_world.world import ModelNetWorld

records = load_manifest(Path("outputs/manifests/modelnet10_test_manifest.jsonl"))
world = ModelNetWorld.from_record(
    records[0],
    dataset_root=Path("../ModelNet10"),
    image_dir=Path("outputs/images"),
)

photo_obs = world.photo(azimuth_deg=0, elevation_deg=20)
ray_obs = world.raycast(azimuth_deg=45, elevation_deg=30)

print(photo_obs)
print(ray_obs)
```

如果直接运行这个示例，请确保 Python 能找到 `src/`。最简单方式是在仓库根目录下设置：

```bash
export PYTHONPATH=src
```

Windows PowerShell 中对应写法是：

```powershell
$env:PYTHONPATH = "src"
```
