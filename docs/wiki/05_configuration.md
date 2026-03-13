<!-- PAGE_ID: edge_infer_05_configuration -->
<details>
<summary>📚 Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [src/compatibility/unified_config.h:1-148](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_config.h#L1-L148)
- [src/compatibility/unified_config.cpp:1-200](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_config.cpp#L1-L200)
- [src/compatibility/unified_status.h:1-107](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_status.h#L1-L107)
- [src/compatibility/unified_status.cpp:1-100](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_status.cpp#L1-L100)
- [src/compatibility/unified_type.h:1-72](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_type.h#L1-L72)
- [models/config/21.json:1-43](https://github.com/territoryLiu/edge_infer/blob/HEAD/models/config/21.json#L1-L43)
- [models/config/30.json:1-43](https://github.com/territoryLiu/edge_infer/blob/HEAD/models/config/30.json#L1-L43)

</details>

# 配置系统

> **Related Pages**: [[任务类型|04_tasks.md]], [[扩展功能|06_extensions.md]]

---

<!-- BEGIN:AUTOGEN edge_infer_05_config_overview -->
## 配置概览

edge_infer 使用 JSON 格式的配置文件管理模型参数，通过 `UnifiedConfig` 类提供统一的配置访问接口。配置系统支持：

- 从 JSON 文件加载配置
- 从 JSON 对象解析配置
- 配置序列化和反序列化
- 类型安全的配置访问

### 配置文件位置

配置文件通常存放在 `models/config/` 目录下，文件名使用模型索引命名，如 `21.json`、`30.json` 等。

Sources: [src/compatibility/unified_config.h:63-144](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_config.h#L63-L144)
<!-- END:AUTOGEN edge_infer_05_config_overview -->

---

<!-- BEGIN:AUTOGEN edge_infer_05_config_unified -->
## 统一配置结构

`UnifiedConfig` 结构体包含模型推理所需的所有参数。

### 基础配置

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preferred_backend` | BackendType | AUTO | 首选后端类型 |
| `model_path` | string | "" | 模型文件路径 |
| `model_index` | int | 0 | 模型索引 |
| `task_name` | string | "" | 任务名称 |

### 模型配置

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_task` | string | "" | 任务类型（detection/segmentation） |
| `model_type` | string | "" | 模型类型（yolov8/rtdetr 等） |
| `classes` | vector<string> | {} | 类别名称列表 |
| `mapSize` | vector<vector<int>> | {} | FPN 层尺寸映射 |
| `model_input_size` | vector<int> | {} | 模型输入尺寸 [W, H] |

### 推理参数

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `conf` | float | 0.5f | 置信度阈值 |
| `iou` | float | 0.4f | IOU 阈值（NMS 用） |
| `num_threads` | int | 1 | 推理线程数 |
| `input_data_type` | string | "uint8" | 输入数据类型 |

### 加载配置

```cpp
// 从文件加载
UnifiedConfig config = UnifiedConfig::fromFile("/path/to/config.json", model_index);

// 从 JSON 对象加载
nlohmann::json json_obj = /* ... */;
UnifiedConfig config = UnifiedConfig::fromJson(json_obj, config_path, model_index);

// 获取任务类型
TaskType task_type = config.getTaskType();

// 获取后端类型
BackendType backend = config.getBackendType();
```

Sources: [src/compatibility/unified_config.h:63-130](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_config.h#L63-L130)
<!-- END:AUTOGEN edge_infer_05_config_unified -->

---

<!-- BEGIN:AUTOGEN edge_infer_05_config_status -->
## 状态码系统

`UnifiedStatus` 枚举定义了框架中所有可能的操作状态和错误码，`UnifiedException` 类提供了统一的异常处理机制。

### 状态码列表

| 状态码 | 值 | 说明 |
|--------|-----|------|
| `SUCCESS` | 0 | 成功 |
| `BACKEND_NOT_AVAILABLE` | 1 | 后端不可用 |
| `MODEL_LOAD_FAILED` | 2 | 模型加载失败 |
| `INFERENCE_FAILED` | 3 | 推理失败 |
| `INVALID_CONFIG` | 4 | 无效配置 |
| `MEMORY_ERROR` | 5 | 内存错误 |
| `INITIALIZATION_FAILED` | 6 | 初始化失败 |
| `INVALID_INPUT` | 7 | 无效输入 |
| `INVALID_OUTPUT` | 8 | 无效输出 |
| `ENGINE_NOT_INITIALIZED` | 10 | 引擎未初始化 |

### 异常处理

```cpp
try {
    auto task = TaskFactory::createTask(task_type, backend, config);
    task->run(image, results);
} catch (const UnifiedException& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    std::cerr << "Status: " << getUnifiedStatusString(e.getStatus()) << std::endl;
}
```

### 后端类型

| 后端 | 枚举值 | 说明 |
|------|--------|------|
| AUTO | `BackendType::AUTO` | 自动选择 |
| RKNN | `BackendType::RKNN` | 瑞芯微 NPU |
| ASCEND | `BackendType::ASCEND` | 华为 NPU |
| TENSORRT | `BackendType::TENSORRT` | NVIDIA GPU |

Sources: [src/compatibility/unified_status.h:14-46](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_status.h#L14-L46), [src/compatibility/unified_status.h:55-86](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_status.h#L55-L86)
<!-- END:AUTOGEN edge_infer_05_config_status -->

---

<!-- BEGIN:AUTOGEN edge_infer_05_config_example -->
## 配置示例

以下是一个完整的模型配置文件示例：

```json
{
    "task_name": "酵母",
    "preferred_backend": "tensorrt",
    "model_task": "segmentation",
    "model_type": "yolov8",
    "model_file": "BC1600.21.20250618.engine",
    "classes": [
        "alive",
        "dead",
        "CM"
    ],
    "mapSize": [
        [160, 160],
        [80, 80],
        [40, 40]
    ],
    "model_input_size": [1280, 1280],
    "conf": 0.25,
    "iou": 0.5,
    "gray_dead": false,
    "dead_slide": false,
    "enhance": false,
    "Particle_size_calibration": 3,
    "large_object_classes": ["CM"],
    "num_threads": 4,
    "not_plot": false,
    "model_index": 21,
    "input_data_type": "uint8"
}
```

### 配置字段说明

| 字段 | 说明 |
|------|------|
| `task_name` | 任务显示名称 |
| `preferred_backend` | 首选后端（auto/tensorrt/rknn/ascend） |
| `model_task` | 任务类型（detection/segmentation/classification） |
| `model_type` | 模型架构（yolov8/rtdetr 等） |
| `model_file` | 模型文件名（相对路径） |
| `classes` | 类别名称列表 |
| `mapSize` | FPN 特征图尺寸 |
| `model_input_size` | 模型输入尺寸 [宽度, 高度] |
| `conf` | 置信度阈值 |
| `iou` | NMS IOU 阈值 |
| `large_object_classes` | 大目标类别（用于大尺寸图像处理） |

Sources: [models/config/21.json:1-43](https://github.com/territoryLiu/edge_infer/blob/HEAD/models/config/21.json#L1-L43)
<!-- END:AUTOGEN edge_infer_05_config_example -->

---

## 过滤参数

<!-- This section is manually maintained -->

`FilterParams` 结构用于大尺寸图像处理时的结果过滤：

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `min_confidence` | float | 0.5f | 最小置信度阈值 |
| `min_area` | float | 0.0f | 最小区域面积 |
| `max_area` | float | 10000.0f | 最大区域面积 |
| `enable_nms` | bool | true | 是否启用 NMS |
| `nms_threshold` | float | 0.4f | NMS 阈值 |
| `max_aspect_ratio` | float | 1000.0f | 最大长宽比 |
| `roundness_min` | float | 0.0f | 最小圆度 |
| `roundness_max` | float | 1.0f | 最大圆度 |