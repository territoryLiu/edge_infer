<!-- PAGE_ID: edge_infer_03_backends -->
<details>
<summary>📚 Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [src/backends/rknn/engine/rknn_engine.h:1-41](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/rknn/engine/rknn_engine.h#L1-L41)
- [src/backends/rknn/engine/rknn_engine.cpp:1-200](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/rknn/engine/rknn_engine.cpp#L1-L200)
- [src/backends/tensorrt/engine/tensorrt_engine.h:1-176](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/tensorrt/engine/tensorrt_engine.h#L1-L176)
- [src/backends/tensorrt/engine/tensorrt_engine.cpp:1-300](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/tensorrt/engine/tensorrt_engine.cpp#L1-L300)
- [src/backends/ascend/engine/ascend_engine.h:1-44](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/ascend/engine/ascend_engine.h#L1-L44)
- [src/backends/ascend/engine/ascend_engine.cpp:1-200](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/ascend/engine/ascend_engine.cpp#L1-L200)

</details>

# 推理后端

> **Related Pages**: [[系统架构|02_architecture.md]], [[任务类型|04_tasks.md]]

---

<!-- BEGIN:AUTOGEN edge_infer_03_backends_overview -->
## 后端概览

edge_infer 支持三种主流边缘推理后端，覆盖瑞芯微 NPU、NVIDIA GPU 和华为 NPU 三大硬件平台。所有后端都实现统一的 `InferenceEngine` 接口，提供一致的调用方式。

| 后端类型 | 枚举值 | 平台 | 模型格式 |
|----------|--------|------|----------|
| RKNN | `BackendType::RKNN` | 瑞芯微 RK3588 等 | `.rknn` |
| TensorRT | `BackendType::TENSORRT` | NVIDIA GPU | `.engine` / `.plan` |
| Ascend | `BackendType::ASCEND` | 华为昇腾 | `.om` |

### 后端选择策略

后端工厂 `BackendFactory` 支持手动指定和自动选择两种模式：

- **手动指定**：通过 `createInferenceEngine(backend, model_path)` 显式指定后端
- **自动选择**：通过 `createAutoBackend(model_path)` 自动检测可用后端

自动选择的优先级顺序为：RKNN > TensorRT > Ascend。

Sources: [src/compatibility/unified_status.h:40-45](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_status.h#L40-L45), [src/inference/backend_factory.cpp:131-149](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/inference/backend_factory.cpp#L131-L149)
<!-- END:AUTOGEN edge_infer_03_backends_overview -->

---

<!-- BEGIN:AUTOGEN edge_infer_03_backends_rknn -->
## RKNN 后端

RKNN 后端专为瑞芯微 NPU 设计，支持 RK3588 等 Rockchip 系列芯片。

### 引擎实现

`RKEngine` 类实现了 `InferenceEngine` 接口，封装了 RKNN API 的调用。

| 方法 | 说明 |
|------|------|
| `LoadModelFile()` | 加载 `.rknn` 模型文件，初始化 RKNN 上下文 |
| `Run()` | 执行推理，支持 INT8/FP16 输出格式转换 |
| `GetInputShapes()` | 获取模型输入张量信息 |
| `GetOutputShapes()` | 获取模型输出张量信息 |

### 编译配置

在 CMakeLists.txt 中启用 RKNN 后端：

```cmake
option(USE_RKNN "Use RKNN NPU" ON)
set(RKNN_API_INCLUDE_PATH "/path/to/rknpu2/runtime/Linux/librknn_api/include")
set(RKNN_API_LIB_PATH "/path/to/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so")
```

### 目录结构

```
src/backends/rknn/
├── engine/
│   ├── rknn_engine.h      # 引擎头文件
│   └── rknn_engine.cpp    # 引擎实现
├── process/
│   ├── rag_preprocess.h   # 预处理工具
│   └── rag_preprocess.cpp
└── task/
    ├── base.h/cpp         # RKNN 基础任务类
    ├── detect.h/cpp       # 检测任务
    └── segment.h/cpp      # 分割任务
```

Sources: [src/backends/rknn/engine/rknn_engine.h:15-40](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/rknn/engine/rknn_engine.h#L15-L40), [CMakeLists.txt:60-84](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L60-L84)
<!-- END:AUTOGEN edge_infer_03_backends_rknn -->

---

<!-- BEGIN:AUTOGEN edge_infer_03_backends_tensorrt -->
## TensorRT 后端

TensorRT 后端专为 NVIDIA GPU 设计，支持 CUDA 加速和 FP16/INT8 量化推理。

### 引擎实现

`TensorRTEngine` 类实现了 `InferenceEngine` 接口，封装了 TensorRT API 的调用。

| 组件 | 说明 |
|------|------|
| `TensorRTLogger` | TensorRT 日志处理器，单例模式 |
| `runtime_` | TensorRT 运行时 |
| `engine_` | TensorRT 引擎 |
| `context_` | 执行上下文 |
| `bindings_` | GPU 内存绑定 |
| `stream_` | CUDA 流 |

### 特性

- 支持 FP32、FP16、INT8 精度
- CUDA 核函数加速预处理和后处理
- 自动内存管理

### 编译配置

```cmake
option(USE_TENSORRT "Use TensorRT GPU" OFF)
set(CUDA_HOME "/usr/local/cuda-11.8")
set(TENSORRT_HOME "/usr")
```

### 目录结构

```
src/backends/tensorrt/
├── engine/
│   ├── tensorrt_engine.h      # 引擎头文件
│   └── tensorrt_engine.cpp    # 引擎实现
├── process/
│   ├── cuda_preprocess.cu/.h  # CUDA 预处理
│   └── cuda_postprocess.cu/.h # CUDA 后处理
└── task/
    ├── base.h/cpp             # TensorRT 基础任务类
    ├── detect.h/cpp           # 检测任务
    └── segment.h/cpp          # 分割任务
```

Sources: [src/backends/tensorrt/engine/tensorrt_engine.h:66-171](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/tensorrt/engine/tensorrt_engine.h#L66-L171), [CMakeLists.txt:86-113](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L86-L113)
<!-- END:AUTOGEN edge_infer_03_backends_tensorrt -->

---

<!-- BEGIN:AUTOGEN edge_infer_03_backends_ascend -->
## Ascend 后端

Ascend 后端专为华为昇腾 NPU 设计，支持 Atlas 系列芯片。

### 引擎实现

`AscendEngine` 类实现了 `InferenceEngine` 接口，封装了 Ascend ACL API 的调用。

| 组件 | 说明 |
|------|------|
| `model_` | ACL 模型实例 |
| `context_` | ACL 上下文 |
| `deviceId_` | 设备 ID |

### 依赖

- Ascend Toolkit（含 ACL 库）
- AclLite 辅助库

### 编译配置

```cmake
option(USE_ASCEND "Use Ascend NPU" OFF)
set(ASCEND_DDK_PATH "/usr/local/Ascend/ascend-toolkit/latest")
set(ASCEND_LIB_PATH "/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64/stub")
```

### 目录结构

```
src/backends/ascend/
├── engine/
│   ├── acl_resource.hpp     # ACL 资源管理
│   ├── ascend_engine.h      # 引擎头文件
│   └── ascend_engine.cpp    # 引擎实现
└── task/
    ├── base.h/cpp           # Ascend 基础任务类
    ├── detect.h/cpp         # 检测任务
    └── segment.h/cpp        # 分割任务
```

Sources: [src/backends/ascend/engine/ascend_engine.h:13-43](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/backends/ascend/engine/ascend_engine.h#L13-L43), [CMakeLists.txt:33-57](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L33-L57)
<!-- END:AUTOGEN edge_infer_03_backends_ascend -->

---

## 后端对比

<!-- This section is manually maintained -->

| 特性 | RKNN | TensorRT | Ascend |
|------|------|----------|--------|
| 平台 | 瑞芯微 NPU | NVIDIA GPU | 华为 NPU |
| 精度 | INT8/FP16 | FP32/FP16/INT8 | FP16/INT8 |
| 预处理加速 | CPU | CUDA | DVPP |
| 典型设备 | RK3588 | Jetson/RTX | Atlas 200 |
| 部署难度 | 低 | 中 | 中高 |

选择建议：
- **RKNN**：适合低成本边缘设备，如智能摄像头、IoT 网关
- **TensorRT**：适合需要高性能的场景，如服务器推理、自动驾驶
- **Ascend**：适合华为生态，如 Atlas 开发者套件