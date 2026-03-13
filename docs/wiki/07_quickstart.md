<!-- PAGE_ID: edge_infer_07_quickstart -->
<details>
<summary>📚 Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [src/infer_single.cpp:1-91](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/infer_single.cpp#L1-L91)
- [src/infer_oversize.cpp:1-100](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/infer_oversize.cpp#L1-L100)
- [CMakeLists.txt:1-279](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L1-L279)

</details>

# 快速开始

> **Related Pages**: [[项目概述|01_overview.md]], [[系统架构|02_architecture.md]]

---

<!-- BEGIN:AUTOGEN edge_infer_07_qs_prerequisites -->
## 环境要求

### 编译环境

| 组件 | 版本要求 | 说明 |
|------|----------|------|
| CMake | 3.11+ | 构建系统 |
| C++ 编译器 | C++17 | 支持 C++17 标准 |
| OpenCV | 4.x | 图像处理库 |

### 后端依赖（根据目标平台选择）

| 后端 | 依赖 | 目标平台 |
|------|------|----------|
| RKNN | rknpu2 SDK | 瑞芯微 RK3588 等 |
| TensorRT | TensorRT 8.x + CUDA 11.x | NVIDIA GPU |
| Ascend | Ascend Toolkit | 华为昇腾 Atlas |

### 环境变量

```bash
# RKNN
export RKNN_API_INCLUDE_PATH=/path/to/rknpu2/runtime/Linux/librknn_api/include
export RKNN_API_LIB_PATH=/path/to/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so

# TensorRT
export CUDA_HOME=/usr/local/cuda-11.8
export TENSORRT_HOME=/usr

# Ascend
export DDK_PATH=/usr/local/Ascend/ascend-toolkit/latest
export NPU_HOST_LIB=/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64/stub
```

Sources: [CMakeLists.txt:1-143](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L1-L143)
<!-- END:AUTOGEN edge_infer_07_qs_prerequisites -->

---

<!-- BEGIN:AUTOGEN edge_infer_07_qs_build -->
## 编译构建

### 1. 克隆代码

```bash
git clone https://github.com/territoryLiu/edge_infer.git
cd edge_infer
```

### 2. 配置后端

编辑 `CMakeLists.txt`，选择需要启用的后端：

```cmake
option(USE_ASCEND "Use Ascend NPU" OFF)
option(USE_RKNN "Use RKNN NPU" ON)    # 启用 RKNN
option(USE_TENSORRT "Use TensorRT GPU" OFF)
```

### 3. 编译

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

### 4. 输出文件

编译成功后生成以下文件：

| 文件 | 说明 |
|------|------|
| `libedge_infer_unified.so` | 统一推理库 |
| `infer_single` | 单图推理示例程序 |
| `infer_oversize` | 大图推理示例程序 |

### 5. 运行示例

```bash
# 单图推理
./infer_single

# 大图推理
./infer_oversize
```

Sources: [CMakeLists.txt:148-278](https://github.com/territoryLiu/edge_infer/blob/HEAD/CMakeLists.txt#L148-L278)
<!-- END:AUTOGEN edge_infer_07_qs_build -->

---

<!-- BEGIN:AUTOGEN edge_infer_07_qs_usage -->
## 使用示例

### 单图推理流程

```mermaid
sequenceDiagram
    participant Main as 主程序
    participant Config as UnifiedConfig
    participant Factory as TaskFactory
    participant Task as InferBase
    participant Image as OpenCV

    Main->>Config: fromFile(config_path)
    Config-->>Main: config
    Main->>Factory: createTaskFromConfig(backend, config)
    Factory->>Factory: 创建引擎
    Factory->>Factory: 创建任务
    Factory-->>Main: task
    Main->>Image: imread(image_path)
    Image-->>Main: Mat
    Main->>Task: run(image, detections)
    Task->>Task: preprocess()
    Task->>Task: engine_->Run()
    Task->>Task: postprocess()
    Task-->>Main: detections
    Main->>Main: DrawResults(image, detections)
```

### 完整示例代码

```cpp
#include <opencv2/opencv.hpp>
#include "inference/task_factory.h"
#include "compatibility/unified_config.h"
#include "compatibility/cv_draw.hpp"

int main(int argc, char** argv) {
    // 初始化日志
    g_log_level = LOG_LEVEL_INFO;

    // 加载配置
    std::string config_path = "/path/to/models";
    int model_index = 21;
    edge_infer::UnifiedConfig config =
        edge_infer::UnifiedConfig::fromFile(config_path, model_index);

    // 创建推理任务
    std::unique_ptr<InferBase> task =
        edge_infer::TaskFactory::createTaskFromConfig(
            config.getBackendType(), config);

    // 读取图像
    cv::Mat image = cv::imread("/path/to/image.jpg");

    // 执行推理
    std::vector<Detection> detections;
    task->run(image, detections);

    // 绘制结果
    DrawResults(image, detections);

    // 保存结果
    cv::imwrite("output.jpg", image);

    return 0;
}
```

### 关键步骤说明

| 步骤 | 代码 | 说明 |
|------|------|------|
| 1 | `UnifiedConfig::fromFile()` | 从配置文件加载模型参数 |
| 2 | `TaskFactory::createTaskFromConfig()` | 创建推理任务实例 |
| 3 | `task->run()` | 执行推理 |
| 4 | `DrawResults()` | 绘制检测结果 |

### 检测结果字段

`Detection` 结构包含以下信息：

```cpp
struct Detection {
    int class_id;              // 类别 ID
    std::string className;     // 类别名称
    float confidence;          // 置信度
    cv::Rect box;              // 边界框
    std::vector<cv::Point> segmentationPoints;  // 分割轮廓
    // ... 更多字段
};
```

Sources: [src/infer_single.cpp:14-90](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/infer_single.cpp#L14-L90), [src/compatibility/unified_result.h:15-91](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/compatibility/unified_result.h#L15-L91)
<!-- END:AUTOGEN edge_infer_07_qs_usage -->

---

## 进阶用法

<!-- This section is manually maintained -->

### 批量推理

```cpp
// 批量处理图像
for (const auto& img_path : image_paths) {
    cv::Mat image = cv::imread(img_path);
    std::vector<Detection> detections;
    task->run(image, detections);
    // 处理结果...
}
```

### 自定义后处理

继承 `InferBase` 并重写 `postprocess()` 方法：

```cpp
class CustomDetectInfer : public InferBase {
protected:
    bool postprocess(const std::vector<tensor_data_s>& outputs,
                     std::vector<Detection>& objects) override {
        // 自定义后处理逻辑
        return true;
    }
};
```

### 多线程推理

对于大尺寸图像处理，使用 `OversizeProcessor`：

```cpp
#include "extensions/oversize/oversize_processor.h"

oversize::OversizeProcessor processor(config_path, model_index);
processor.initialize();

std::vector<Detection> detections;
FilterParams filter;
filter.min_confidence = 0.5f;

processor.process(large_image, detections, filter);
```

### 常见问题

| 问题 | 解决方案 |
|------|----------|
| 后端不可用 | 检查 CMakeLists.txt 中的 option 设置 |
| 模型加载失败 | 确认模型路径和格式正确 |
| 内存不足 | 减小 batch size 或切片尺寸 |
| 推理速度慢 | 检查是否启用了硬件加速 |