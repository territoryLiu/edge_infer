<!-- PAGE_ID: edge_infer_04_tasks -->
<details>
<summary>📚 Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [src/inference/task_type.h:1-63](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_type.h#L1-L63)
- [src/inference/task_factory.h:1-146](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.h#L1-L146)
- [src/inference/task_factory.cpp:1-284](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.cpp#L1-L284)
- [src/backends/rknn/task/detect.h:1-62](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/rknn/task/detect.h#L1-L62)
- [src/backends/rknn/task/segment.h](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/rknn/task/segment.h)

</details>

# 任务类型

> **Related Pages**: [[推理后端|03_backends.md]], [[配置系统|05_configuration.md]]

---

<!-- BEGIN:AUTOGEN edge_infer_04_tasks_overview -->
## 任务类型概览

edge_infer 支持多种计算机视觉任务类型，通过统一的接口和工厂模式实现任务的灵活创建和切换。

| 任务类型 | 枚举值 | 字符串标识 | 说明 |
|----------|--------|------------|------|
| 目标检测 | `TaskType::DETECT` | `"detection"` | 检测图像中的目标并返回边界框 |
| 实例分割 | `TaskType::SEGMENT` | `"segmentation"` | 检测目标并返回分割掩码 |
| 图像分类 | `TaskType::CLASSIFY` | `"classify"` | 图像分类（预留接口） |
| 关键点检测 | `TaskType::KEYPOINT` | `"keypoint"` | 姿态估计（预留接口） |

### 任务类型转换

`task_type.h` 提供了字符串和枚举之间的转换函数：

```cpp
// 字符串转枚举
TaskType type = stringToTaskType("detection");  // -> TaskType::DETECT

// 枚举转字符串
std::string str = taskTypeToString(TaskType::SEGMENT);  // -> "segmentation"
```

Sources: [src/inference/task_type.h:20-59](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_type.h#L20-L59)
<!-- END:AUTOGEN edge_infer_04_tasks_overview -->

---

<!-- BEGIN:AUTOGEN edge_infer_04_tasks_detect -->
## 目标检测

目标检测任务是 YOLOv8 模型的核心功能，用于在图像中定位和分类目标物体。

### 检测结果结构

每个检测结果包含以下字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `class_id` | int | 类别 ID |
| `className` | string | 类别名称 |
| `confidence` | float | 置信度分数 |
| `box` | cv::Rect | 边界框 [x, y, width, height] |
| `box_confidence` | float | 边界框置信度 |

### 后端支持

| 后端 | 检测任务类 | 说明 |
|------|------------|------|
| RKNN | `RKNNDetectInfer` | RKNN 检测实现 |
| TensorRT | `TensorRTDetectInfer` | TensorRT 检测实现 |
| Ascend | `AscendDetectInfer` | Ascend 检测实现 |

### 后处理流程

1. 解析输出张量（FPN 多尺度特征图）
2. 应用置信度阈值过滤
3. 执行 NMS（非极大值抑制）
4. 坐标变换（还原到原始图像尺寸）

Sources: [src/backends/rknn/task/detect.h:19-61](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/rknn/task/detect.h#L19-L61), [src/compatibility/unified_result.h:15-45](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_result.h#L15-L45)
<!-- END:AUTOGEN edge_infer_04_tasks_detect -->

---

<!-- BEGIN:AUTOGEN edge_infer_04_tasks_segment -->
## 实例分割

实例分割任务在目标检测的基础上，额外输出目标的分割掩码。

### 分割结果扩展

除了检测结果的字段外，分割结果还包含：

| 字段 | 类型 | 说明 |
|------|------|------|
| `segmentationPoints` | vector<Point> | 分割轮廓点 |
| `mask` | cv::Mat | 分割掩码（可选） |
| `mask_confidence` | float | 分割置信度 |
| `contour_area` | float | 轮廓面积 |
| `center` | Point2f | 轮廓质心 |

### 后端支持

| 后端 | 分割任务类 | 说明 |
|------|------------|------|
| RKNN | `RKNNSegmentInfer` | RKNN 分割实现 |
| TensorRT | `TensorRTSegmentInfer` | TensorRT 分割实现 |
| Ascend | `AscendSegmentInfer` | Ascend 分割实现 |

### 后处理流程

1. 解析检测输出（边界框和类别）
2. 解析分割输出（原型掩码）
3. 应用掩码系数生成实例掩码
4. 执行 NMS 并合并重叠掩码
5. 计算轮廓和面积特征

Sources: [src/compatibility/unified_result.h:27-34](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_result.h#L27-L34)
<!-- END:AUTOGEN edge_infer_04_tasks_segment -->

---

<!-- BEGIN:AUTOGEN edge_infer_04_tasks_factory -->
## 任务工厂

`TaskFactory` 是创建推理任务的核心工厂类，协调后端引擎和任务适配器的创建。

```mermaid
graph TD
    A["createTaskFromConfig"] --> B["inferTaskTypeFromConfig"]
    B --> C["createTask"]
    C --> D["createTaskInternal"]
    D --> E["BackendFactory::createInferenceEngine"]
    D --> F["createYoloV8Model"]
    E --> G{"后端类型"}
    G -->|"RKNN"| H["RKEngine"]
    G -->|"TensorRT"| I["TensorRTEngine"]
    G -->|"Ascend"| J["AscendEngine"]
    F --> K{"任务类型"}
    K -->|"DETECT"| L["RKNNDetectInfer / TensorRTDetectInfer / AscendDetectInfer"]
    K -->|"SEGMENT"| M["RKNNSegmentInfer / TensorRTSegmentInfer / AscendSegmentInfer"]
```

### 创建流程

| 步骤 | 方法 | 说明 |
|------|------|------|
| 1 | `createTaskFromConfig()` | 从配置自动创建任务 |
| 2 | `inferTaskTypeFromConfig()` | 从配置推断任务类型 |
| 3 | `BackendFactory::createInferenceEngine()` | 创建推理引擎 |
| 4 | `createYoloV8Model()` | 创建 YOLOv8 模型适配器 |

### 使用示例

```cpp
// 方式1：从配置创建
UnifiedConfig config = UnifiedConfig::fromFile("config.json");
auto task = TaskFactory::createTaskFromConfig(config.getBackendType(), config);

// 方式2：显式指定任务类型
auto task = TaskFactory::createTask(TaskType::DETECT, BackendType::RKNN, config);

// 执行推理
std::vector<Detection> results;
task->run(image, results);
```

Sources: [src/inference/task_factory.cpp:40-181](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.cpp#L40-L181), [src/inference/task_factory.h:51-86](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.h#L51-L86)
<!-- END:AUTOGEN edge_infer_04_tasks_factory -->

---

## 扩展新任务类型

<!-- This section is manually maintained -->

要添加新的任务类型，需要：

1. 在 `task_type.h` 中添加新的枚举值
2. 创建继承自 `InferBase` 的任务类
3. 在 `TaskFactory::createYoloV8Model()` 中添加创建逻辑
4. 为每个后端实现具体的任务类

示例：添加关键点检测任务

```cpp
// 1. task_type.h
enum class TaskType {
    CLASSIFY,
    DETECT,
    SEGMENT,
    KEYPOINT  // 新增
};

// 2. 创建任务类
class RKNNKeypointInfer : public RknnBase {
    // 实现后处理逻辑
};

// 3. 在工厂中注册
case TaskType::KEYPOINT:
    if (engine->getBackendType() == BackendType::RKNN) {
        return std::make_unique<RKNNKeypointInfer>(config, engine);
    }
    // ...
```