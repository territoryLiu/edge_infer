# edge_infer 文档

跨平台边缘推理框架文档目录。

## 文档导航

| 文档 | 描述 |
|------|------|
| [README.md](README.md) | 项目介绍和快速概览 |
| [QUICKSTART.md](QUICKSTART.md) | 快速开始指南 |
| [wiki/](wiki/) | 详细 Wiki 文档 |

## Wiki 文档

详细的技术文档位于 `wiki/` 目录：

| 页面 | 描述 |
|------|------|
| [项目概述](wiki/01_overview.md) | 项目简介、核心特性、技术栈 |
| [系统架构](wiki/02_architecture.md) | 架构设计、核心模块、数据流 |
| [推理后端](wiki/03_backends.md) | RKNN、TensorRT、Ascend 后端 |
| [任务类型](wiki/04_tasks.md) | 检测、分割等任务类型 |
| [配置系统](wiki/05_configuration.md) | 统一配置和状态码 |
| [扩展功能](wiki/06_extensions.md) | 大尺寸图像处理 |
| [快速开始](wiki/07_quickstart.md) | 编译和使用指南 |

## 快速链接

- **编译指南**: 参见 [QUICKSTART.md](QUICKSTART.md) 或 [wiki/07_quickstart.md](wiki/07_quickstart.md)
- **配置示例**: `models/config/` 目录下的 JSON 文件
- **示例代码**: `src/infer_single.cpp` 和 `src/infer_oversize.cpp`

## 贡献

欢迎提交 Issue 和 Pull Request！
