# Wiki 文档生成摘要

## 生成信息

| 项目 | 值 |
|------|-----|
| 项目名称 | edge_infer |
| 生成时间 | 2026-03-13 |
| 语言 | 中文 (zh-CN) |
| Git 仓库 | https://github.com/territoryLiu/edge_infer.git |

## 文档结构

```
docs/wiki/
├── toc.yaml                 # 目录定义
├── _context/
│   └── context_pack.json    # 项目上下文
├── _reports/
│   ├── structure_validation.json  # 结构验证报告
│   └── mermaid_invalid.json       # Mermaid 验证报告
├── 01_overview.md           # 项目概述
├── 02_architecture.md       # 系统架构
├── 03_backends.md           # 推理后端
├── 04_tasks.md              # 任务类型
├── 05_configuration.md      # 配置系统
├── 06_extensions.md         # 扩展功能
└── 07_quickstart.md         # 快速开始
```

## 页面统计

| 页面 | 文件名 | 章节 | 状态 |
|------|--------|------|------|
| 项目概述 | 01_overview.md | 4 | ✅ |
| 系统架构 | 02_architecture.md | 3 | ✅ |
| 推理后端 | 03_backends.md | 4 | ✅ |
| 任务类型 | 04_tasks.md | 4 | ✅ |
| 配置系统 | 05_configuration.md | 4 | ✅ |
| 扩展功能 | 06_extensions.md | 4 | ✅ |
| 快速开始 | 07_quickstart.md | 3 | ✅ |

**总计**: 7 页面, 24 章节

## 源文件引用

本次生成引用了以下源文件：

### 核心模块
- `src/inference/engine.h` - 推理引擎抽象接口
- `src/inference/infer_base.h` - 推理基类
- `src/inference/backend_factory.h/cpp` - 后端工厂
- `src/inference/task_factory.h/cpp` - 任务工厂
- `src/inference/task_type.h` - 任务类型枚举

### 后端实现
- `src/backends/rknn/engine/rknn_engine.h` - RKNN 引擎
- `src/backends/tensorrt/engine/tensorrt_engine.h` - TensorRT 引擎
- `src/backends/ascend/engine/ascend_engine.h` - Ascend 引擎

### 兼容性层
- `src/compatibility/unified_config.h` - 统一配置
- `src/compatibility/unified_status.h` - 统一状态码
- `src/compatibility/unified_result.h` - 统一结果
- `src/compatibility/unified_type.h` - 统一类型

### 扩展功能
- `src/extensions/oversize/oversize_processor.h` - 大图处理器
- `src/extensions/oversize/image_slicer.h` - 图像切片器
- `src/extensions/oversize/result_merger.h` - 结果合并器

### 示例和配置
- `src/infer_single.cpp` - 单图推理示例
- `src/infer_oversize.cpp` - 大图推理示例
- `models/config/21.json` - 模型配置示例
- `CMakeLists.txt` - 构建配置

## Mermaid 图表

文档中包含以下 Mermaid 图表：

| 页面 | 图表类型 | 描述 |
|------|----------|------|
| 项目概述 | flowchart | 架构概览图 |
| 系统架构 | flowchart | 核心模块关系图 |
| 系统架构 | flowchart | 模块组成图 |
| 系统架构 | sequence | 数据流时序图 |
| 任务类型 | flowchart | 任务工厂创建流程图 |
| 扩展功能 | flowchart | 大图处理流程图 |
| 快速开始 | sequence | 单图推理时序图 |

**总计**: 7 个图表, 全部有效 ✅

## 验证结果

### 文档结构验证
- ✅ 所有页面都有 PAGE_ID 标记
- ✅ 所有 AUTOGEN 节都有正确的 BEGIN/END 标记
- ✅ 节 ID 与 TOC 定义匹配
- ✅ 无孤立项或重复项

### Mermaid 验证
- ✅ 所有图表使用 `graph TD` 方向
- ✅ 所有节点文本使用双引号
- ✅ 无特殊字符在子图名称中
- ✅ 无源文件引用在图表内

## 项目概要

**edge_infer** 是一个跨平台边缘推理框架，主要特性：

1. **多后端支持**: RKNN (瑞芯微 NPU)、TensorRT (NVIDIA GPU)、Ascend (华为 NPU)
2. **统一接口**: 通过工厂模式提供一致的 API
3. **多任务类型**: 支持目标检测、实例分割等任务
4. **扩展功能**: 大尺寸图像切片处理
5. **模块化设计**: 易于扩展新后端和任务类型

## 后续维护

### 更新文档

当源代码发生变化时，可重新运行文档生成以更新内容：

1. **增量更新**: 只更新变化的章节
2. **手动内容**: PAGE_ID 和 AUTOGEN 标记外的内容会被保留

### 添加新页面

1. 编辑 `toc.yaml` 添加新页面定义
2. 重新运行文档生成

### 修改页面结构

1. 修改 `toc.yaml` 中的节定义
2. 重新生成受影响的页面

---

*此报告由 openwiki 自动生成*
