<!-- PAGE_ID: edge_infer_06_extensions -->
<details>
<summary>📚 Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [src/extensions/oversize/oversize_processor.h:1-136](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/oversize_processor.h#L1-L136)
- [src/extensions/oversize/oversize_processor.cpp:1-300](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/oversize_processor.cpp#L1-L300)
- [src/extensions/oversize/image_slicer.h:1-66](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/image_slicer.h#L1-L66)
- [src/extensions/oversize/image_slicer.cpp:1-150](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/image_slicer.cpp#L1-L150)
- [src/extensions/oversize/result_merger.h:1-85](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/result_merger.h#L1-L85)
- [src/extensions/oversize/result_merger.cpp:1-250](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/result_merger.cpp#L1-L250)
- [src/infer_oversize.cpp:1-100](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/infer_oversize.cpp#L1-L100)

</details>

# 扩展功能

> **Related Pages**: [[配置系统|05_configuration.md]], [[快速开始|07_quickstart.md]]

---

<!-- BEGIN:AUTOGEN edge_infer_06_ext_overview -->
## 扩展功能概览

edge_infer 提供了扩展功能模块，用于处理特定场景的推理需求。目前主要包含大尺寸图像处理功能，该功能通过图像切片和结果合并实现对超大图像的高效推理。

### 模块结构

```
src/extensions/oversize/
├── oversize_processor.h/cpp   # 大尺寸图像处理器
├── image_slicer.h/cpp         # 图像切片器
└── result_merger.h/cpp        # 结果合并器
```

### 核心类

| 类 | 说明 |
|------|------|
| `OversizeProcessor` | 大尺寸图像处理主类，协调切片和合并 |
| `ImageSlicer` | 图像切片器，将大图切割为小图 |
| `ResultMerger` | 结果合并器，合并切片检测结果 |

Sources: [src/extensions/oversize/oversize_processor.h:34-133](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/oversize_processor.h#L34-L133)
<!-- END:AUTOGEN edge_infer_06_ext_overview -->

---

<!-- BEGIN:AUTOGEN edge_infer_06_ext_oversize -->
## 大尺寸图像处理

`OversizeProcessor` 是大尺寸图像处理的核心类，采用生产者-消费者模式实现切片推理的并行处理。

```mermaid
graph TD
    A["输入大尺寸图像"] --> B["ImageSlicer"]
    B --> C["切片队列"]
    C --> D["推理线程池"]
    D --> E["切片结果"]
    E --> F["ResultMerger"]
    F --> G["合并后结果"]

    subgraph "生产者-消费者模式"
        B -->|"生产切片"| C
        C -->|"消费切片"| D
    end
```

### 处理流程

1. **图像切片**：将大图像按指定尺寸和重叠区域切割成多个切片
2. **并行推理**：使用多线程对切片进行并行推理
3. **结果合并**：合并各切片的检测结果，处理边缘重叠区域
4. **NMS 过滤**：对合并后的结果进行非极大值抑制

### 主要方法

| 方法 | 说明 |
|------|------|
| `initialize()` | 初始化处理器和推理引擎 |
| `process()` | 处理大尺寸图像 |
| `visualize()` | 可视化结果 |
| `isInitialized()` | 检查初始化状态 |

### 使用示例

```cpp
// 创建处理器
oversize::OversizeProcessor processor(config_path, model_index);

// 初始化
processor.initialize();

// 处理图像
std::vector<Detection> detections;
FilterParams filter;
filter.min_confidence = 0.5f;
processor.process(image, detections, filter);

// 可视化
processor.visualize(image, detections, true);
```

Sources: [src/extensions/oversize/oversize_processor.h:34-133](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/oversize_processor.h#L34-L133)
<!-- END:AUTOGEN edge_infer_06_ext_oversize -->

---

<!-- BEGIN:AUTOGEN edge_infer_06_ext_slicer -->
## 图像切片器

`ImageSlicer` 负责将大尺寸图像切割成多个小切片，支持自定义切片尺寸和重叠区域。

### 切片参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `slice_width` | 640 | 切片宽度 |
| `slice_height` | 640 | 切片高度 |
| `overlap_x` | 100 | X 轴重叠像素 |
| `overlap_y` | 100 | Y 轴重叠像素 |

### 切片信息结构

```cpp
struct SliceInfo {
    cv::Mat slice;           // 切片图像
    int slice_id;            // 切片ID
    int x_offset;            // X轴偏移
    int y_offset;            // Y轴偏移
    int original_width;      // 原始宽度
    int original_height;     // 原始高度
    int row_index;           // 行索引
    int col_index;           // 列索引
};
```

### 使用方法

```cpp
// 创建切片器
oversize::ImageSlicer slicer(640, 640, 100, 100);

// 切割图像
std::vector<SliceInfo> slices = slicer.slice(large_image);

// 获取切片总数
int count = slicer.getSliceCount(image_width, image_height);
```

重叠区域的作用：确保跨切片边界的对象能够被完整检测，在结果合并阶段通过 NMS 消除重复检测。

Sources: [src/extensions/oversize/image_slicer.h:9-62](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/image_slicer.h#L9-L62)
<!-- END:AUTOGEN edge_infer_06_ext_slicer -->

---

<!-- BEGIN:AUTOGEN edge_infer_06_ext_merger -->
## 结果合并器

`ResultMerger` 负责合并多个切片的检测结果，处理边缘重叠区域和重复检测。

### 合并流程

1. **坐标映射**：将切片坐标转换为原始图像坐标
2. **边缘过滤**：过滤切片边缘的不可靠检测
3. **边缘大目标合并**：合并跨切片的大目标
4. **NMS 抑制**：消除重叠的重复检测框

### 合并参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `iou_threshold` | 0.45f | NMS IOU 阈值 |
| `filter_edge` | true | 是否过滤边缘检测 |
| `edge_threshold` | 3 | 边缘阈值（像素） |
| `min_area` | 0 | 最小面积阈值 |

### 大目标处理

`large_object_classes` 配置项指定哪些类别是大目标。大目标可能跨越多个切片，需要特殊处理：

- 在所有切片中收集同一大目标的检测框
- 使用更大的重叠区域确保完整检测
- 合并时优先保留面积最大的检测框

### 使用方法

```cpp
// 创建合并器
oversize::ResultMerger merger(0.45f, true, 3, 0);

// 合并结果
std::unordered_set<std::string> large_classes = {"CM", "person"};
std::vector<Detection> merged = merger.merge(
    slice_results,      // 各切片的检测结果
    slice_infos,        // 切片信息
    large_classes,      // 大目标类别
    class_names         // 所有类别名称
);
```

Sources: [src/extensions/oversize/result_merger.h:12-82](https://github.com/territoryLiu/edge_infer/blob/HEAD/src/extensions/oversize/result_merger.h#L12-L82)
<!-- END:AUTOGEN edge_infer_06_ext_merger -->

---

## 性能优化建议

<!-- This section is manually maintained -->

### 切片尺寸选择

| 图像尺寸 | 推荐切片 | 重叠区域 |
|----------|----------|----------|
| 2K (2048×1536) | 640×640 | 80-100px |
| 4K (3840×2160) | 1280×1280 | 100-150px |
| 8K (7680×4320) | 1280×1280 | 150-200px |

### 线程数配置

```cpp
// 在配置中设置
"num_threads": 4  // 根据 CPU 核心数调整
```

### 内存管理

- 切片数量 = (W/slice_w) × (H/slice_h)
- 每个切片约占用：slice_w × slice_h × 3 字节
- 总内存 ≈ 切片数量 × 切片大小 × 线程数