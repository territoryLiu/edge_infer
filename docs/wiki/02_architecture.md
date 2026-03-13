<!-- PAGE_ID: edge_infer_02_architecture -->
<details>
<summary>📚 Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [src/inference/engine.h:1-105](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/engine.h#L1-L105)
- [src/inference/infer_base.h:1-120](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/infer_base.h#L1-L120)
- [src/inference/backend_factory.h:1-118](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/backend_factory.h#L1-L118)
- [src/inference/task_factory.h:1-146](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.h#L1-L146)
- [src/inference/task_type.h:1-63](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_type.h#L1-L63)
- [src/compatibility/unified_config.h:1-148](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_config.h#L1-L148)
- [src/compatibility/unified_result.h:1-94](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_result.h#L1-L94)
- [src/compatibility/unified_status.h:1-107](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_status.h#L1-L107)

</details>

# 系统架构

> **Related Pages**: [[项目概述|01_overview.md]], [[推理后端|03_backends.md]]

---

<!-- BEGIN:AUTOGEN edge_infer_02_arch_overview -->
## 架构概览

edge_infer 采用分层架构设计，将推理框架分为三层：**应用层**、**核心层**和**后端层**。这种设计实现了业务逻辑与底层硬件的解耦，便于扩展新的硬件支持和任务类型。

```mermaid
graph TD
    subgraph 应用层
        A1["infer_single"]
        A2["infer_oversize"]
    end

    subgraph 核心层
        B1["TaskFactory"]
        B2["InferBase"]
        B3["BackendFactory"]
        B4["UnifiedConfig"]
    end

    subgraph 后端层
        C1["RKEngine"]
        C2["TensorRTEngine"]
        C3["AscendEngine"]
    end

    subgraph 兼容层
        D1["unified_type"]
        D2["unified_status"]
        D3["unified_result"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2
    B2 --> B3
    B3 --> C1
    B3 --> C2
    B3 --> C3
    B2 --> D1
    B2 --> D2
    B2 --> D3
    B4 --> B1
```

### 设计原则

| 原则 | 说明 |
|------|------|
| 依赖倒置 | 核心层依赖抽象接口，不依赖具体实现 |
| 单一职责 | 每个模块只负责一个功能域 |
| 开闭原则 | 通过工厂模式支持扩展，无需修改现有代码 |
| 接口隔离 | 细粒度接口设计，客户端只依赖需要的接口 |

Sources: [src/inference/engine.h:35-103](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/engine.h#L35-L103), [src/inference/task_factory.h:37-55](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.h#L37-L55)
<!-- END:AUTOGEN edge_infer_02_arch_overview -->

---

<!-- BEGIN:AUTOGEN edge_infer_02_arch_core_modules -->
## 核心模块

### 推理引擎抽象接口

`InferenceEngine` 是所有后端引擎的统一抽象接口，定义了模型加载、推理执行等核心功能。

```mermaid
graph TD
    A["InferenceEngine"] --> B["LoadModelFile"]
    A --> C["GetInputShapes"]
    A --> D["GetOutputShapes"]
    A --> E["Run"]
    A --> F["getBackendType"]
    A --> G["isInitialized"]

    H["RKEngine"] -.->|实现| A
    I["TensorRTEngine"] -.->|实现| A
    J["AscendEngine"] -.->|实现| A
```

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| `LoadModelFile` | model_file: const char* | UnifiedStatus | 加载模型文件并初始化引擎 |
| `GetInputShapes` | 无 | vector<tensor_attr_s>& | 获取输入张量属性 |
| `GetOutputShapes` | 无 | vector<tensor_attr_s>& | 获取输出张量属性 |
| `Run` | inputs, outputs, want_float | UnifiedStatus | 执行推理计算 |

### 推理基类

`InferBase` 封装了完整的推理流程：预处理 → 推理 → 后处理。

| 成员变量 | 类型 | 说明 |
|----------|------|------|
| `engine_` | shared_ptr<InferenceEngine> | 推理引擎实例 |
| `taskType_` | TaskType | 当前任务类型 |
| `modelW_` / `modelH_` | int | 模型输入尺寸 |
| `confThreshold_` | float | 置信度阈值 |
| `iouThreshold_` | float | IOU 阈值 |

| 虚方法 | 说明 |
|--------|------|
| `preprocess()` | 输入预处理（子类可重写） |
| `postprocess()` | 输出后处理（子类必须实现） |

### 后端工厂

`BackendFactory` 负责创建不同硬件后端的推理引擎实例，封装后端选择逻辑。

| 方法 | 说明 |
|------|------|
| `createInferenceEngine()` | 根据指定后端类型创建引擎 |
| `createAutoBackend()` | 自动选择最佳后端 |
| `getAvailableBackends()` | 获取可用后端列表 |
| `isBackendAvailable()` | 检查后端是否可用 |

后端优先级顺序：**RKNN > TensorRT > Ascend**。

### 任务工厂

`TaskFactory` 负责创建不同任务类型的推理实例，协调引擎创建和模型适配器。

| 方法 | 说明 |
|------|------|
| `createTask()` | 根据任务类型和后端创建推理实例 |
| `createTaskFromConfig()` | 从配置自动推断任务类型并创建 |
| `getSupportedTasks()` | 获取指定后端支持的任务类型 |

Sources: [src/inference/engine.h:35-103](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/engine.h#L35-L103), [src/inference/infer_base.h:49-115](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/infer_base.h#L49-L115), [src/inference/backend_factory.h:45-81](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/backend_factory.h#L45-L81), [src/inference/task_factory.h:51-92](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.h#L51-L92)
<!-- END:AUTOGEN edge_infer_02_arch_core_modules -->

---

<!-- BEGIN:AUTOGEN edge_infer_02_arch_data_flow -->
## 数据流

推理过程的数据流从输入图像开始，经过预处理、推理、后处理，最终输出检测结果。

```mermaid
sequenceDiagram
    participant App as 应用程序
    participant TF as TaskFactory
    participant BF as BackendFactory
    participant IE as InferenceEngine
    participant IB as InferBase

    App->>TF: createTaskFromConfig(config)
    TF->>BF: createInferenceEngine(backend, model_path)
    BF->>IE: 创建引擎实例
    IE-->>BF: 引擎指针
    BF-->>TF: 引擎指针
    TF->>IB: 创建任务实例(config, engine)
    IB-->>TF: 任务实例
    TF-->>App: 任务实例

    App->>IB: run(image, detections)
    IB->>IB: preprocess(image)
    IB->>IE: Run(inputs, outputs)
    IE-->>IB: 输出张量
    IB->>IB: postprocess(outputs, detections)
    IB-->>App: 检测结果
```

### 推理流程详解

1. **初始化阶段**
   - 加载配置文件，解析模型参数
   - 根据配置选择后端，创建推理引擎
   - 加载模型文件，初始化引擎

2. **预处理阶段**
   - 图像缩放（Letterbox）
   - 颜色空间转换
   - 数据归一化
   - 内存布局调整（NHWC → NCHW）

3. **推理阶段**
   - 拷贝输入数据到设备内存
   - 执行推理计算
   - 拷贝输出数据到主机内存

4. **后处理阶段**
   - 解析输出张量
   - 应用置信度过滤
   - 执行 NMS（非极大值抑制）
   - 坐标变换（还原到原始图像）

Sources: [src/inference/task_factory.cpp:40-67](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.cpp#L40-L67), [src/inference/backend_factory.cpp:27-57](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/backend_factory.cpp#L27-L57)
<!-- END:AUTOGEN edge_infer_02_arch_data_flow -->

---

## 架构决策记录

<!-- This section is manually maintained -->

### 为什么选择工厂模式？

工厂模式将对象创建逻辑与使用逻辑分离，使得：
- 新增后端只需实现 `InferenceEngine` 接口并在工厂中注册
- 客户端代码无需关心具体后端实现
- 支持运行时动态选择后端

### 为什么需要兼容性层？

兼容性层提供：
- 统一的数据类型定义（`tensor_attr_s`, `tensor_data_s`）
- 统一的状态码和异常处理
- 统一的配置和结果结构

这使得不同硬件平台的数据格式差异对上层透明。