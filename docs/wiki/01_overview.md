<!-- PAGE_ID: edge_infer_01_overview -->
<details>
<summary>📚 Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [CMakeLists.txt:1-279](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L1-L279)
- [src/inference/engine.h:1-105](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/engine.h#L1-L105)
- [src/inference/infer_base.h:1-120](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/infer_base.h#L1-L120)
- [src/inference/backend_factory.h:1-118](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/backend_factory.h#L1-L118)
- [src/inference/task_factory.h:1-146](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_factory.h#L1-L146)

</details>

# 项目概述

> **Related Pages**: [[系统架构|02_architecture.md]], [[推理后端|03_backends.md]]

---

<!-- BEGIN:AUTOGEN edge_infer_01_overview_intro -->
## 项目简介

**edge_infer** 是一个跨平台边缘推理框架，提供统一的推理接口，支持多种硬件后端（RKNN、TensorRT、Ascend）。该项目采用 C++17 标准开发，主要面向边缘设备上的深度学习模型推理场景，支持 YOLOv8 等模型的检测和分割任务。

项目的核心设计理念是通过统一的抽象接口屏蔽底层硬件差异，让开发者能够以最小的代码改动在不同硬件平台间切换。框架采用工厂模式和策略模式，实现了推理引擎和任务类型的解耦。

```mermaid
graph TD
    A["应用程序"] --> B["TaskFactory"]
    B --> C["InferBase"]
    C --> D["BackendFactory"]
    D --> E{"选择后端"}
    E -->|"RKNN"| F["RKEngine"]
    E -->|"TensorRT"| G["TensorRTEngine"]
    E -->|"Ascend"| H["AscendEngine"]
    F --> I["硬件 NPU/GPU"]
    G --> I
    H --> I
```

Sources: [src/inference/engine.h:35-103](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/engine.h#L35-L103), [src/inference/backend_factory.h:33-117](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/backend_factory.h#L33-L117)
<!-- END:AUTOGEN edge_infer_01_overview_intro -->

---

<!-- BEGIN:AUTOGEN edge_infer_01_overview_features -->
## 核心特性

### 多后端支持

| 后端 | 平台 | 说明 |
|------|------|------|
| RKNN | 瑞芯微 NPU (RK3588等) | 支持 INT8 量化推理 |
| TensorRT | NVIDIA GPU | 支持 CUDA 加速和 FP16/INT8 |
| Ascend | 华为 NPU | 支持昇腾 AI 处理器 |

框架通过条件编译实现后端选择，在 CMakeLists.txt 中配置：

```cmake
option(USE_ASCEND "Use Ascend NPU" OFF)
option(USE_RKNN "Use RKNN NPU" ON)
option(USE_TENSORRT "Use TensorRT GPU" OFF)
```

### 统一推理接口

`InferenceEngine` 抽象类定义了统一的推理接口：

| 方法 | 说明 |
|------|------|
| `LoadModelFile()` | 加载模型文件 |
| `GetInputShapes()` | 获取输入张量形状 |
| `GetOutputShapes()` | 获取输出张量形状 |
| `Run()` | 执行推理 |
| `getBackendType()` | 获取后端类型 |
| `isInitialized()` | 检查初始化状态 |

### 多任务类型支持

| 任务类型 | 枚举值 | 说明 |
|----------|--------|------|
| 目标检测 | `TaskType::DETECT` | YOLOv8 检测模型 |
| 实例分割 | `TaskType::SEGMENT` | YOLOv8 分割模型 |
| 图像分类 | `TaskType::CLASSIFY` | 分类任务（预留） |
| 关键点检测 | `TaskType::KEYPOINT` | 姿态估计（预留） |

Sources: [CMakeLists.txt:16-18](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L16-L18), [src/inference/engine.h:54-84](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/engine.h#L54-L84), [src/inference/task_type.h:20-26](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/task_type.h#L20-L26)
<!-- END:AUTOGEN edge_infer_01_overview_features -->

---

<!-- BEGIN:AUTOGEN edge_infer_01_overview_tech_stack -->
## 技术栈

### 构建系统

| 组件 | 版本要求 | 说明 |
|------|----------|------|
| CMake | 3.11+ | 构建系统 |
| C++ 标准 | C++17 | 语言标准 |
| OpenCV | 必需 | 图像处理 |

### 硬件依赖

| 后端 | 依赖库 | 头文件路径 |
|------|--------|------------|
| RKNN | rknpu2 SDK | `rknn_api.h` |
| TensorRT | TensorRT 8.x | `NvInfer.h` |
| Ascend | Ascend Toolkit | `acl/acl.h` |

### 源码语言分布

| 语言 | 文件数量 | 占比 |
|------|----------|------|
| C++ | 42 | 52.5% |
| C/C++ Header | 28 | 35.0% |
| CUDA | 2 | 2.5% |
| CMake | 8 | 10.0% |

Sources: [CMakeLists.txt:1-11](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L1-L11), [CMakeLists.txt:27-30](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L27-L30)
<!-- END:AUTOGEN edge_infer_01_overview_tech_stack -->

---

<!-- BEGIN:AUTOGEN edge_infer_01_overview_structure -->
## 项目结构

```
edge_infer/
├── CMakeLists.txt              # 主构建文件
├── models/
│   └── config/                 # 模型配置文件
│       ├── 21.json             # 酵母分割模型配置
│       └── 30.json             # 其他模型配置
├── src/
│   ├── backends/               # 推理后端实现
│   │   ├── ascend/             # 华为 Ascend 后端
│   │   ├── rknn/               # 瑞芯微 RKNN 后端
│   │   └── tensorrt/           # NVIDIA TensorRT 后端
│   ├── compatibility/          # 兼容性层
│   │   ├── unified_config.h    # 统一配置
│   │   ├── unified_result.h    # 统一结果
│   │   ├── unified_status.h    # 统一状态码
│   │   └── unified_type.h      # 统一类型定义
│   ├── extensions/             # 扩展功能
│   │   └── oversize/           # 大尺寸图像处理
│   ├── inference/              # 推理核心
│   │   ├── engine.h            # 引擎抽象接口
│   │   ├── infer_base.h        # 推理基类
│   │   ├── backend_factory.h   # 后端工厂
│   │   └── task_factory.h      # 任务工厂
│   ├── infer_single.cpp        # 单图推理示例
│   └── infer_oversize.cpp      # 大图推理示例
└── .vscode/                    # VS Code 配置
```

### 核心目录说明

| 目录 | 说明 |
|------|------|
| `src/backends/` | 各硬件后端的引擎和任务实现 |
| `src/inference/` | 推理框架核心，包含工厂类和抽象接口 |
| `src/compatibility/` | 跨平台兼容性层，提供统一的数据结构和状态码 |
| `src/extensions/` | 扩展功能模块，如大尺寸图像处理 |

Sources: [CMakeLists.txt:148-183](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L148-L183)
<!-- END:AUTOGEN edge_infer_01_overview_structure -->

---

## 开发说明

<!-- This section is manually maintained -->

本项目采用模块化设计，开发者可以根据目标平台选择编译相应的后端支持。详细的使用方法请参阅 [[快速开始|07_quickstart.md]] 页面。