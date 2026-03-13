# edge_infer 快速开始指南

本指南帮助你快速上手 edge_infer 跨平台边缘推理框架。

## 目录

- [环境要求](#环境要求)
- [安装依赖](#安装依赖)
- [编译构建](#编译构建)
- [运行示例](#运行示例)
- [配置说明](#配置说明)
- [常见问题](#常见问题)

## 环境要求

### 基础环境

| 组件 | 版本要求 |
|------|----------|
| CMake | 3.11+ |
| C++ 编译器 | C++17 支持 |
| OpenCV | 4.x |

### 平台依赖（选择其一）

| 平台 | 依赖 |
|------|------|
| 瑞芯微 NPU | rknpu2 SDK |
| NVIDIA GPU | TensorRT 8.x + CUDA 11.x |
| 华为 NPU | Ascend Toolkit |

## 安装依赖

### Ubuntu / Debian

```bash
# 安装基础依赖
sudo apt update
sudo apt install -y cmake g++ libopencv-dev

# 安装 Git
sudo apt install -y git
```

### RKNN 环境（瑞芯微 NPU）

```bash
# 设置环境变量
export RKNN_API_INCLUDE_PATH=/path/to/rknpu2/runtime/Linux/librknn_api/include
export RKNN_API_LIB_PATH=/path/to/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so
```

### TensorRT 环境（NVIDIA GPU）

```bash
# 设置环境变量
export CUDA_HOME=/usr/local/cuda-11.8
export TENSORRT_HOME=/usr
```

### Ascend 环境（华为 NPU）

```bash
# 设置环境变量
export DDK_PATH=/usr/local/Ascend/ascend-toolkit/latest
export NPU_HOST_LIB=/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64/stub
```

## 编译构建

### 1. 克隆代码

```bash
git clone https://github.com/territoryLiu/edge_infer.git
cd edge_infer
```

### 2. 选择后端

编辑 `CMakeLists.txt`，启用目标后端：

```cmake
# 选择一个或多个后端
option(USE_ASCEND "Use Ascend NPU" OFF)
option(USE_RKNN "Use RKNN NPU" ON)      # 启用 RKNN
option(USE_TENSORRT "Use TensorRT GPU" OFF)
```

### 3. 编译

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

### 4. 验证编译

```bash
# 检查生成的库
ls -la libedge_infer_unified.so

# 检查示例程序
ls -la infer_single infer_oversize
```

## 运行示例

### 单图推理

1. 准备模型和配置文件：

```bash
# 创建模型目录
mkdir -p models/config

# 放置模型文件
# 例如: models/BC1600.21.20250618.engine
```

2. 创建配置文件 `models/config/21.json`：

```json
{
    "task_name": "检测任务",
    "preferred_backend": "tensorrt",
    "model_task": "detection",
    "model_type": "yolov8",
    "model_file": "your_model.engine",
    "classes": ["class1", "class2", "class3"],
    "model_input_size": [640, 640],
    "conf": 0.5,
    "iou": 0.4
}
```

3. 修改并运行示例：

```cpp
// 编辑 src/infer_single.cpp
int model_index = 21;  // 配置文件索引
std::string base_config_path = "/path/to/models";
std::string img_folder = "/path/to/images";
```

```bash
./infer_single
```

### 大图推理

```cpp
// 编辑 src/infer_oversize.cpp
// 配置模型路径和图像路径

./infer_oversize
```

## 配置说明

### 配置文件字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `task_name` | string | 任务名称 |
| `preferred_backend` | string | 后端类型：auto/tensorrt/rknn/ascend |
| `model_task` | string | 任务类型：detection/segmentation |
| `model_type` | string | 模型类型：yolov8/rtdetr |
| `model_file` | string | 模型文件名 |
| `classes` | array | 类别名称列表 |
| `model_input_size` | array | 输入尺寸 [W, H] |
| `conf` | float | 置信度阈值 (0-1) |
| `iou` | float | NMS IOU 阈值 (0-1) |
| `num_threads` | int | 推理线程数 |

### 后端配置

```json
{
    "preferred_backend": "tensorrt"
}
```

可选值：
- `auto` - 自动选择
- `rknn` - 瑞芯微 NPU
- `tensorrt` - NVIDIA GPU
- `ascend` - 华为 NPU

## 代码示例

### 基础使用

```cpp
#include <opencv2/opencv.hpp>
#include "inference/task_factory.h"
#include "compatibility/unified_config.h"

int main() {
    // 1. 加载配置
    edge_infer::UnifiedConfig config =
        edge_infer::UnifiedConfig::fromFile("/path/to/models", 21);

    // 2. 创建推理任务
    auto task = edge_infer::TaskFactory::createTaskFromConfig(
        config.getBackendType(), config);

    // 3. 读取图像
    cv::Mat image = cv::imread("/path/to/image.jpg");

    // 4. 执行推理
    std::vector<Detection> results;
    task->run(image, results);

    // 5. 处理结果
    for (const auto& det : results) {
        std::cout << "Class: " << det.className
                  << ", Conf: " << det.confidence
                  << ", Box: " << det.box << std::endl;
    }

    return 0;
}
```

### 大图处理

```cpp
#include "extensions/oversize/oversize_processor.h"

int main() {
    // 创建处理器
    oversize::OversizeProcessor processor("/path/to/models", 21);
    processor.initialize();

    // 处理大图
    cv::Mat large_image = cv::imread("large_image.jpg");
    std::vector<Detection> results;

    FilterParams filter;
    filter.min_confidence = 0.5f;
    processor.process(large_image, results, filter);

    // 可视化
    processor.visualize(large_image, results, true);
    cv::imwrite("output.jpg", large_image);

    return 0;
}
```

## 常见问题

### 编译问题

**Q: 找不到 OpenCV**

```bash
# Ubuntu
sudo apt install libopencv-dev

# 或指定路径
cmake -DOpenCV_DIR=/path/to/opencv ..
```

**Q: 找不到 CUDA**

```bash
# 检查 CUDA 安装
ls /usr/local/cuda-11.8/bin/nvcc

# 设置环境变量
export CUDA_HOME=/usr/local/cuda-11.8
```

**Q: RKNN 头文件找不到**

```bash
# 确保 rknpu2 SDK 已安装
export RKNN_API_INCLUDE_PATH=/path/to/rknpu2/runtime/Linux/librknn_api/include
```

### 运行问题

**Q: 模型加载失败**

- 检查模型文件路径是否正确
- 检查模型格式是否与后端匹配（.rknn / .engine / .om）
- 检查配置文件中的 `model_file` 字段

**Q: 推理结果为空**

- 降低置信度阈值 `conf`
- 检查类别名称是否正确
- 确认模型输入尺寸与配置一致

**Q: 内存不足**

- 减小 `num_threads` 参数
- 对于大图，减小切片尺寸

## 下一步

- 查看详细 [Wiki 文档](wiki/)
- 阅读 [系统架构](wiki/02_architecture.md)
- 了解 [推理后端](wiki/03_backends.md)
- 配置 [模型参数](wiki/05_configuration.md)

## 获取帮助

- 提交 Issue: https://github.com/territoryLiu/edge_infer/issues
- 查看源码: https://github.com/territoryLiu/edge_infer
