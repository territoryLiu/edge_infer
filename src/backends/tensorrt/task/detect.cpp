/**
 * @file detect.cpp
 * @brief TensorRT检测任务实现
 * @author AI Assistant
 * @date 2025
 */

#include "detect.h"
#include "backends/tensorrt/engine/tensorrt_engine.h"
#ifdef USE_CUDA_PROCESS
#include "process/cuda_preprocess.h"
#include "process/cuda_postprocess.h"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
// Include the header where colorPalette is defined
#include "compatibility/cv_draw.hpp"

namespace edge_infer {
namespace tensorrt {

// Define the DetectRect structure for CPU processing
typedef struct {
    float xmin;
    float ymin;
    float xmax;
    float ymax;
    float score;
    int classId;
} DetectRect;

// Define the IOU function
static float calculate_iou(float xmin1, float ymin1, float xmax1, float ymax1,
                           float xmin2, float ymin2, float xmax2, float ymax2) {
    float area1 = (xmax1 - xmin1) * (ymax1 - ymin1);
    float area2 = (xmax2 - xmin2) * (ymax2 - ymin2);
    
    float inter_xmin = std::max(xmin1, xmin2);
    float inter_ymin = std::max(ymin1, ymin2);
    float inter_xmax = std::min(xmax1, xmax2);
    float inter_ymax = std::min(ymax1, ymax2);
    
    float inter_width = std::max(0.0f, inter_xmax - inter_xmin);
    float inter_height = std::max(0.0f, inter_ymax - inter_ymin);
    float inter_area = inter_width * inter_height;
    
    float union_area = area1 + area2 - inter_area;
    
    return (union_area > 0) ? (inter_area / union_area) : 0.0f;
}

// 新的构造函数（推荐使用）- 支持依赖注入
TensorRTDetectInfer::TensorRTDetectInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine)
    : TensorRTBase(config, engine)
#ifdef USE_CUDA_PROCESS
    , max_boxes_(MAX_IMAGE_BOXES)
#else
    , max_boxes_(0)  // 在 CPU 模式下不使用这个值
#endif
    , gpu_output_array_(nullptr)
    , cpu_output_array_(nullptr)
    , output_array_size_(0)
    , detection_buffers_allocated_(false) {

#ifdef USE_CUDA_PROCESS
    // 只在 CUDA 模式下分配检测专用缓冲区
    if (!allocateDetectionBuffers()) {
        NN_LOG_ERROR("Failed to allocate detection buffers");
        return;
    }
#endif
    
    NN_LOG_INFO("TensorRTDetectInfer initialized successfully with dependency injection");
}

TensorRTDetectInfer::~TensorRTDetectInfer() {
    deallocateDetectionBuffers();
    NN_LOG_DEBUG("TensorRTDetectInfer destroyed");
}

bool TensorRTDetectInfer::allocateDetectionBuffers() {
#ifndef USE_CUDA_PROCESS
    // CPU 模式下不需要分配这些缓冲区
    return true;
#else
    // CUDA 模式下的原有实现
    if (detection_buffers_allocated_) {
        return true;
    }
    
    // 计算输出数组大小：1个计数 + max_boxes * NUM_BOX_ELEMENT
    output_array_size_ = (1 + max_boxes_ * NUM_BOX_ELEMENT) * sizeof(float);
    
    // 分配GPU内存
    cudaError_t cuda_ret = cudaMalloc(&gpu_output_array_, output_array_size_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to allocate GPU output array buffer: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 分配CPU内存
    cpu_output_array_ = new float[1 + max_boxes_ * NUM_BOX_ELEMENT];
    if (!cpu_output_array_) {
        NN_LOG_ERROR("Failed to allocate CPU output array buffer");
        deallocateDetectionBuffers();
        return false;
    }
    
    detection_buffers_allocated_ = true;
    NN_LOG_DEBUG("Detection buffers allocated successfully, size: %zu bytes", output_array_size_);
    
    return true;
#endif
}

void TensorRTDetectInfer::deallocateDetectionBuffers() {
#ifndef USE_CUDA_PROCESS
    // CPU 模式下不需要释放这些缓冲区
    return;
#else
    // CUDA 模式下的原有实现
    NN_LOG_DEBUG("Deallocating detection buffers. gpu_output_array_: %p, cpu_output_array_: %p", 
                 gpu_output_array_, cpu_output_array_);
    
    if (gpu_output_array_) {
        NN_LOG_DEBUG("Freeing GPU output array: %p", gpu_output_array_);
        cudaError_t err = cudaFree(gpu_output_array_);
        if (err != cudaSuccess) {
            NN_LOG_ERROR("Failed to free GPU output array: %s", cudaGetErrorString(err));
        }
        gpu_output_array_ = nullptr;
    }
    
    if (cpu_output_array_) {
        NN_LOG_DEBUG("Deleting CPU output array: %p", cpu_output_array_);
        delete[] cpu_output_array_;
        cpu_output_array_ = nullptr;
    }
    
    detection_buffers_allocated_ = false;
    NN_LOG_DEBUG("Detection buffers deallocated");
#endif
}

void TensorRTDetectInfer::convertCudaDetections(float* cuda_output, std::vector<Detection>& objects) {
#ifdef USE_CUDA_PROCESS
    objects.clear();
    
    int num_detections = static_cast<int>(cuda_output[0]);
    if (num_detections <= 0) {
        NN_LOG_DEBUG("No detections found");
        return;
    }
    
    objects.reserve(num_detections);
    
    for (int i = 0; i < num_detections; ++i) {
        float* detection = cuda_output + 1 + i * NUM_BOX_ELEMENT;
        
        Detection det;
        det.box.x = static_cast<int>(detection[0]);
        det.box.y = static_cast<int>(detection[1]);
        det.box.width = static_cast<int>(detection[2] - detection[0]);
        det.box.height = static_cast<int>(detection[3] - detection[1]);
        det.confidence = detection[4];
        det.class_id = static_cast<int>(detection[5]);
        
        // 设置类别名称
        if (det.class_id >= 0 && det.class_id < static_cast<int>(model_config_.classes.size())) {
            det.className = model_config_.classes[det.class_id];
        } else {
            det.className = "unknown";
        }
        
        // 使用 colorPalette 设置颜色
        if (det.class_id >= 0 && det.class_id < static_cast<int>(colorPalette.size())) {
            det.color = colorPalette[det.class_id];
        } else {
            // 如果类别ID超出调色板范围，使用默认颜色
            det.color = cv::Scalar(128, 128, 128); // 灰色
        }
        
        objects.push_back(det);
    }
    
    NN_LOG_DEBUG("Converted %d CUDA detections to Detection objects", num_detections);
#endif
}

bool TensorRTDetectInfer::getDetectionResult(const std::vector<tensor_data_s>& outputs, 
                                           std::vector<Detection>& objects) {
    // 这个方法提供与RKNN兼容的接口，但实际使用CUDA加速的后处理
    return postprocess(outputs, objects);
}

bool TensorRTDetectInfer::postprocess(const std::vector<tensor_data_s>& outputs, 
                                     std::vector<Detection>& objects) {
#ifndef USE_CUDA_PROCESS
    // CPU后处理实现
    objects.clear();
    
    if (outputs.empty()) {
        NN_LOG_ERROR("No output tensors provided");
        return false;
    }
    
    // 获取输出张量信息
    const auto& output = outputs[0];
    if (!output.data) {
        NN_LOG_ERROR("Output tensor data is null");
        return false;
    }
    
    if (output.attr.n_dims != 3) {
        NN_LOG_ERROR("Unsupported output tensor dimensions for YOLOv8: %d", output.attr.n_dims);
        return false;
    }
    
    int channels = output.attr.dims[1];
    int num_boxes = output.attr.dims[2];
    int num_classes = class_num_;
    
    // 检查输出通道数是否匹配期望的格式
    bool has_objectness = (channels == (4 + 1 + num_classes));
    bool without_objectness = (channels == (4 + num_classes));
    
    // 如果两种格式都不匹配，则报错
    if (!has_objectness && !without_objectness) {
        NN_LOG_ERROR("Output tensor channel count mismatch. Expected %d (with objectness) or %d (without objectness), got %d", 
                     (4 + 1 + num_classes), (4 + num_classes), channels);
        return false;
    }
    
    // 如果是不带objectness的格式，直接使用类别分数作为置信度
    // 如果是带objectness的格式，需要将objectness与类别分数相乘
    
    const float* output_data = static_cast<const float*>(output.data);
    
    std::vector<DetectRect> detectRects;
    
    // Step 1: Decode bounding boxes and filter by confidence
    for (int i = 0; i < num_boxes; ++i) {
        float max_class_score = 0.0f;
        int max_class_id = -1;
        
        if (has_objectness) {
            // Format with separate objectness: [x, y, w, h, objectness, class0, class1, ...]
            // Get objectness score (confidence)
            float objectness = output_data[4 * num_boxes + i];
            
            // Find class with maximum score
            for (int c = 0; c < num_classes; ++c) {
                float class_score = output_data[(5 + c) * num_boxes + i];
                float total_score = objectness * class_score;
                
                if (total_score > max_class_score) {
                    max_class_score = total_score;
                    max_class_id = c;
                }
            }
        } else {
            // Format without separate objectness: [x, y, w, h, class0, class1, ...]
            // Class scores are used directly as confidence
            for (int c = 0; c < num_classes; ++c) {
                float class_score = output_data[(4 + c) * num_boxes + i];
                
                if (class_score > max_class_score) {
                    max_class_score = class_score;
                    max_class_id = c;
                }
            }
        }
        
        // Filter by confidence threshold
        if (max_class_score > confThreshold_) {
            float cx = output_data[0 * num_boxes + i];
            float cy = output_data[1 * num_boxes + i];
            float w = output_data[2 * num_boxes + i];
            float h = output_data[3 * num_boxes + i];
            
            // Convert from center format to corner format
            float xmin = cx - w / 2.0f;
            float ymin = cy - h / 2.0f;
            float xmax = cx + w / 2.0f;
            float ymax = cy + h / 2.0f;
            
            DetectRect rect;
            rect.xmin = xmin;
            rect.ymin = ymin;
            rect.xmax = xmax;
            rect.ymax = ymax;
            rect.score = max_class_score;
            rect.classId = max_class_id;
            
            detectRects.push_back(rect);
        }
    }
    
    // Step 2: Sort by confidence score (descending)
    std::sort(detectRects.begin(), detectRects.end(),
              [](const DetectRect& a, const DetectRect& b) {
                  return a.score > b.score;
              });
    
    // Step 3: Apply Non-Maximum Suppression (NMS)
    for (size_t i = 0; i < detectRects.size(); ++i) {
        if (detectRects[i].classId == -1) // Already suppressed
            continue;
            
        const auto& box1 = detectRects[i];
        
        for (size_t j = i + 1; j < detectRects.size(); ++j) {
            if (detectRects[j].classId == -1) // Already suppressed
                continue;
                
            const auto& box2 = detectRects[j];
            
            // Calculate IoU
            float iou = calculate_iou(
                box1.xmin, box1.ymin, box1.xmax, box1.ymax,
                box2.xmin, box2.ymin, box2.xmax, box2.ymax
            );
            
            // Suppress if IoU is above threshold
            if (iou > iouThreshold_) {
                detectRects[j].classId = -1; // Mark as suppressed
            }
        }
    }
    
    // Step 4: Convert to Detection objects
    objects.clear();
    
    for (const auto& rect : detectRects) {
        if (rect.classId == -1) // Skip suppressed boxes
            continue;
            
        Detection det;
        det.class_id = rect.classId;
        det.confidence = rect.score;
        
        // Scale to original image size
        det.box = cv::Rect(
            static_cast<int>(rect.xmin + 0.5f),
            static_cast<int>(rect.ymin + 0.5f),
            static_cast<int>((rect.xmax - rect.xmin) + 0.5f),
            static_cast<int>((rect.ymax - rect.ymin) + 0.5f)
        );
        
        // Assign class name and color
        if (det.class_id >= 0 && det.class_id < static_cast<int>(classNames_.size())) {
            det.className = classNames_[det.class_id];
        } else {
            det.className = "unknown";
        }
        
        // Use colorPalette for color assignment
        if (det.class_id >= 0 && det.class_id < static_cast<int>(colorPalette.size())) {
            det.color = colorPalette[det.class_id];
        } else {
            // If class_id is out of bounds, assign a default color
            det.color = cv::Scalar(128, 128, 128); // Gray
        }
        
        objects.push_back(det);
    }
    
    NN_LOG_DEBUG("CPU postprocessing completed: %zu objects detected", objects.size());
    return true;
#else
    // CUDA后处理实现（保持不变）
    if (!detection_buffers_allocated_) {
        NN_LOG_ERROR("Detection buffers not allocated");
        return false;
    }
    
    objects.clear();
    
    if (outputs.empty()) {
        NN_LOG_ERROR("No output tensors provided");
        return false;
    }
    
    // 获取输出张量信息
    const auto& output = outputs[0];
    if (!output.data) {
        NN_LOG_ERROR("Output tensor data is null");
        return false;
    }
    
    // 获取输出维度信息
    int num_boxes = 0;
    int output_channels = 0;
    
    if (output.attr.n_dims == 3) {
        // YOLOv8格式: [batch, channels, num_boxes]
        output_channels = output.attr.dims[1];
        num_boxes = output.attr.dims[2];
    } else if (output.attr.n_dims == 2) {
        // 其他YOLO格式: [batch, num_boxes * channels]
        int total_elements = output.attr.dims[1];
        output_channels = class_num_ + 5; // 4个坐标 + 1个置信度 + 类别数
        num_boxes = total_elements / output_channels;
    } else {
        NN_LOG_ERROR("Unsupported output tensor dimensions: %d", output.attr.n_dims);
        return false;
    }
    
    NN_LOG_DEBUG("Output processing: %d boxes, %d channels", num_boxes, output_channels);
    
    // 使用CUDA后处理进行解码和NMS，直接使用YOLOv8解码器
    CudaPostprocessor::decode_and_nms(
        static_cast<float*>(output.data), num_boxes, class_num_, output_channels,
        confThreshold_, iouThreshold_,
        gpu_affine_matrix_, gpu_output_array_,
        max_boxes_, cuda_stream_);
    
    // 同步CUDA流
    cudaError_t cuda_ret = cudaStreamSynchronize(cuda_stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to synchronize CUDA stream: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 将结果复制到CPU
    cuda_ret = cudaMemcpy(cpu_output_array_, gpu_output_array_, output_array_size_, cudaMemcpyDeviceToHost);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to copy detection results to CPU: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 转换CUDA检测结果为Detection结构
    convertCudaDetections(cpu_output_array_, objects);
    
    NN_LOG_DEBUG("Postprocessing completed: %zu objects detected", objects.size());
    return true;
#endif
}

} // namespace tensorrt
} // namespace edge_infer