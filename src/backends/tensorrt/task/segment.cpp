/**
 * @file segment.cpp
 * @brief TensorRT实例分割推理实现
 * @author AI Assistant
 * @date 2025
 */

#include "segment.h"
#ifdef USE_CUDA_PROCESS
#include "process/cuda_postprocess.h"
#endif
#include <algorithm>
#include <cmath>
// Include the header where colorPalette and IOU are defined or declare them here
#include "compatibility/cv_draw.hpp"

namespace edge_infer {
namespace tensorrt {

// Define the IOU function if it's not available elsewhere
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
TensorRTSegmentInfer::TensorRTSegmentInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine)
    : TensorRTBase(config, engine) {
    NN_LOG_INFO("TensorRTSegmentInfer initialized with dependency injection");
}

TensorRTSegmentInfer::~TensorRTSegmentInfer() {
    NN_LOG_DEBUG("TensorRTSegmentInfer destroyed");
}

bool TensorRTSegmentInfer::postprocess(const std::vector<tensor_data_s>& outputs, 
                                      std::vector<Detection>& objects) {
#ifndef USE_CUDA_PROCESS
    // CPU后处理实现
    if (outputs.size() < 2 ||
        outputs[0].data == nullptr ||
        outputs[1].data == nullptr) {
        NN_LOG_ERROR("Invalid outputs: size < 2 or data is null");
        return false;
    }

    // 检查输出张量维度
    // 对于分割任务，输出0应该是mask原型(1x32x320x320，4D)，输出1应该是检测结果(1x39x33600，3D)
    if (outputs[0].attr.n_dims != 4 || outputs[1].attr.n_dims != 3) {
        NN_LOG_ERROR("Invalid output tensor dimensions. Expected 4D for mask prototype and 3D for detection outputs. Got %dD and %dD", 
                     outputs[0].attr.n_dims, outputs[1].attr.n_dims);
        return false;
    }

    // 从检测输出张量获取参数 (输出1: 1x39x33600)
    size_t numBoxes = outputs[1].attr.dims[2];  // 33600
    size_t boxAttrs = 4;  // 边界框坐标
    size_t classNum = class_num_;  // 类别数(3)
    size_t objConf = 0;   // 对象置信度
    
    // 检查检测输出通道数是否正确
    if (outputs[1].attr.dims[1] < boxAttrs + objConf + classNum) {
        NN_LOG_ERROR("Insufficient detection output channels. Expected at least %zu, got %d", 
                     boxAttrs + objConf + classNum, outputs[1].attr.dims[1]);
        return false;
    }
    
    // 计算mask系数维度
    size_t maskDim = outputs[1].attr.dims[1] - boxAttrs - objConf - classNum;

    // 从mask原型输出获取参数 (输出0: 1x32x320x320)
    size_t protoChannels = outputs[0].attr.dims[1];  // 32
    size_t protoHeight = outputs[0].attr.dims[2];    // 320
    size_t protoWidth = outputs[0].attr.dims[3];     // 320
    size_t protoSize = protoChannels * protoHeight * protoWidth;

    // 检查原型张量大小
    if (outputs[0].attr.n_elems != static_cast<int64_t>(protoSize)) {
        NN_LOG_ERROR("Prototype tensor size mismatch. Expected: %zu, Actual: %d", 
                     protoSize, outputs[0].attr.n_elems);
        return false;
    }

    // 获取数据指针
    float* detectData = static_cast<float*>(outputs[1].data);  // 检测结果
    float* protoData = static_cast<float*>(outputs[0].data);   // mask原型

    std::vector<SegmentRect> detectRects;

    // Step 1: 解码检测框 + mask 系数
    for (size_t i = 0; i < numBoxes; ++i) {
        // 获取对象置信度
        float objectness = detectData[4 * numBoxes + i];
        
        // 查找最高分数的类别
        float maxScore = 0.0f;
        int maxClassIdx = -1;

        for (size_t j = 0; j < classNum; ++j) {
            float classScore = detectData[(boxAttrs + objConf + j) * numBoxes + i];
            float totalScore = objectness * classScore;  // 对象置信度 * 类别置信度
            
            if (totalScore > maxScore) {
                maxScore = totalScore;
                maxClassIdx = j;
            }
        }

        if (maxScore <= confThreshold_)
            continue;

        SegmentRect rect;
        rect.score = maxScore;
        rect.classId = maxClassIdx;      
        float cx = detectData[0 * numBoxes + i];
        float cy = detectData[1 * numBoxes + i];
        float w = detectData[2 * numBoxes + i];
        float h = detectData[3 * numBoxes + i];

        rect.xmin = cx - w / 2.0f;
        rect.ymin = cy - h / 2.0f;
        rect.xmax = cx + w / 2.0f;
        rect.ymax = cy + h / 2.0f;

        rect.xmin = std::max(0.0f, std::min(rect.xmin, static_cast<float>(modelW_)));
        rect.ymin = std::max(0.0f, std::min(rect.ymin, static_cast<float>(modelH_)));
        rect.xmax = std::max(0.0f, std::min(rect.xmax, static_cast<float>(modelW_)));
        rect.ymax = std::max(0.0f, std::min(rect.ymax, static_cast<float>(modelH_)));

        if (rect.xmin >= rect.xmax || rect.ymin >= rect.ymax)
            continue;

        // 复制 mask 系数（最多 32）
        memset(rect.mask, 0, sizeof(rect.mask));
        int copyDim = std::min(32, static_cast<int>(maskDim));
        for (int k = 0; k < copyDim; ++k) {
            // 确保索引不超出范围
            int channelIndex = boxAttrs + objConf + classNum + k;
            if (channelIndex < static_cast<int>(outputs[1].attr.dims[1])) {
                rect.mask[k] = detectData[channelIndex * numBoxes + i];
            }
        }

        detectRects.push_back(rect);
    }

    // Step 2: 按置信度排序
    std::sort(detectRects.begin(), detectRects.end(),
              [](const SegmentRect& a, const SegmentRect& b) {
                  return a.score > b.score;
              });

    // Step 3: NMS（使用 IOU 函数，标记 classId = -1 抑制）
    for (size_t i = 0; i < detectRects.size(); ++i) {
        if (detectRects[i].classId == -1)
            continue;

        const auto& box1 = detectRects[i];
        for (size_t j = i + 1; j < detectRects.size(); ++j) {
            if (detectRects[j].classId == -1)
                continue;

            const auto& box2 = detectRects[j];
            float iou = calculate_iou(box1.xmin, box1.ymin, box1.xmax, box1.ymax,
                                      box2.xmin, box2.ymin, box2.xmax, box2.ymax);
            if (iou > iouThreshold_) {
                detectRects[j].classId = -1;
            }
        }
    }

    // Step 4: 构造 Detection 结果 + 生成 mask 轮廓
    objects.clear();

    for (const auto& rect : detectRects) {
        if (rect.classId == -1)
            continue;

        Detection det;
        det.class_id = rect.classId;
        det.confidence = rect.score;
        det.box = cv::Rect(
            static_cast<int>(rect.xmin + 0.5f),
            static_cast<int>(rect.ymin + 0.5f),
            static_cast<int>((rect.xmax - rect.xmin) + 0.5f),
            static_cast<int>((rect.ymax - rect.ymin) + 0.5f));
        
        // Ensure class_id is within bounds before accessing colorPalette
        if (det.class_id >= 0 && det.class_id < static_cast<int>(colorPalette.size())) {
            det.color = colorPalette[det.class_id];
        } else {
            // Assign a default color if class_id is out of bounds
            det.color = cv::Scalar(128, 128, 128); // Gray
            NN_LOG_WARNING("Detected object with invalid class_id: %d. Assigning default color.", det.class_id);
        }
        
        det.className = classNames_[det.class_id];

        // 映射到 prototype 特征图的坐标
        int left = static_cast<int>(rect.xmin / modelW_ * protoWidth);
        int right = static_cast<int>(rect.xmax / modelW_ * protoWidth);
        int top = static_cast<int>(rect.ymin / modelH_ * protoHeight);
        int bottom = static_cast<int>(rect.ymax / modelH_ * protoHeight);

        left = std::max(0, std::min(left, static_cast<int>(protoWidth - 1)));
        right = std::max(0, std::min(right, static_cast<int>(protoWidth - 1)));
        top = std::max(0, std::min(top, static_cast<int>(protoHeight - 1)));
        bottom = std::max(0, std::min(bottom, static_cast<int>(protoHeight - 1)));

        if (left >= right || top >= bottom) {
            NN_LOG_INFO("Invalid bbox for mask [%d, %d, %d, %d]", left, top, right, bottom);
            objects.push_back(det);
            continue;
        }

        // 生成 mask
        cv::Mat segMask = cv::Mat::zeros(protoHeight, protoWidth, CV_32FC1);
        for (int h = top; h < bottom; ++h) {
            for (int w = left; w < right; ++w) {
                float val = 0.0f;
                int copyDim = std::min(32, static_cast<int>(protoChannels));
                for (int c = 0; c < copyDim; ++c) {
                    int idx = c * protoHeight * protoWidth + h * protoWidth + w;
                    // 使用实际输出张量大小而不是计算的protoSize
                    if (idx >= 0 && idx < outputs[0].attr.n_elems) {
                        val += rect.mask[c] * protoData[idx];
                    }
                }
                segMask.at<float>(h, w) = 1.0f / (1.0f + std::exp(-val)); // sigmoid
            }
        }

        // 放大到原图大小
        cv::Mat segMaskResized;
        cv::resize(segMask, segMaskResized, cv::Size(static_cast<int>(modelW_), static_cast<int>(modelH_)), 0, 0, cv::INTER_LINEAR);

        // 二值化
        cv::Mat segMask8U, binaryMask;
        segMaskResized.convertTo(segMask8U, CV_8U, 255.0);
        cv::threshold(segMask8U, binaryMask, 127, 255, cv::THRESH_BINARY);

        // 提取轮廓
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(binaryMask, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        if (!contours.empty()) {
            auto largest = std::max_element(contours.begin(), contours.end(),
                                           [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
                                               return cv::contourArea(a) < cv::contourArea(b);
                                           });
            det.segmentationPoints = *largest;
        }

        objects.push_back(det);
    }

    NN_LOG_DEBUG("Segment final detection count: %zu", objects.size());
    return true;
#else
    // CUDA后处理实现（保持不变）
    // 注意：这部分代码可能需要根据实际的CUDA后处理实现进行调整
    // 当前保持原有逻辑不变
    if (outputs.size() < 2 ||
        outputs[0].data == nullptr ||
        outputs[1].data == nullptr) {
        NN_LOG_ERROR("Invalid outputs: size < 2 or data is null");
        return false;
    }

    float* outputData = static_cast<float*>(outputs[0].data);
    float* segData = static_cast<float*>(outputs[1].data);

    size_t numBoxes = outputs[0].attr.dims[2];
    size_t boxAttrs = 4;
    size_t classNum = class_num_;
    size_t maskDim = outputs[0].attr.dims[1] - boxAttrs - classNum;

    size_t protoChannels = outputs[1].attr.dims[1];
    size_t protoHeight = outputs[1].attr.dims[2];
    size_t protoWidth = outputs[1].attr.dims[3];
    size_t protoSize = protoChannels * protoHeight * protoWidth;

    if (outputs[1].attr.n_elems < static_cast<int64_t>(protoSize)) {
        NN_LOG_ERROR("Prototype tensor size mismatch");
        return false;
    }

    std::vector<SegmentRect> detectRects;

    // Step 1: 解码检测框 + mask 系数
    for (size_t i = 0; i < numBoxes; ++i) {
        float maxScore = 0.0f;
        int maxClassIdx = -1;

        for (size_t j = 0; j < classNum; ++j) {
            float score = outputData[(boxAttrs + j) * numBoxes + i];
            if (score > maxScore) {
                maxScore = score;
                maxClassIdx = j;
            }
        }

        if (maxScore <= confThreshold_)
            continue;

        SegmentRect rect;
        rect.score = maxScore;
        rect.classId = maxClassIdx;      
        float cx = outputData[0 * numBoxes + i];
        float cy = outputData[1 * numBoxes + i];
        float w = outputData[2 * numBoxes + i];
        float h = outputData[3 * numBoxes + i];

        rect.xmin = cx - w / 2.0f;
        rect.ymin = cy - h / 2.0f;
        rect.xmax = cx + w / 2.0f;
        rect.ymax = cy + h / 2.0f;

        rect.xmin = std::max(0.0f, std::min(rect.xmin, static_cast<float>(modelW_)));
        rect.ymin = std::max(0.0f, std::min(rect.ymin, static_cast<float>(modelH_)));
        rect.xmax = std::max(0.0f, std::min(rect.xmax, static_cast<float>(modelW_)));
        rect.ymax = std::max(0.0f, std::min(rect.ymax, static_cast<float>(modelH_)));

        if (rect.xmin >= rect.xmax || rect.ymin >= rect.ymax)
            continue;

        // 复制 mask 系数（最多 32）
        memset(rect.mask, 0, sizeof(rect.mask));
        int copyDim = std::min(32, static_cast<int>(maskDim));
        for (int k = 0; k < copyDim; ++k) {
            // 确保索引不超出范围
            int channelIndex = boxAttrs + classNum + k;
            if (channelIndex < static_cast<int>(outputs[0].attr.dims[1])) {
                rect.mask[k] = outputData[channelIndex * numBoxes + i];
            }
        }

        detectRects.push_back(rect);
    }

    // Step 2: 按置信度排序
    std::sort(detectRects.begin(), detectRects.end(),
              [](const SegmentRect& a, const SegmentRect& b) {
                  return a.score > b.score;
              });

    // Step 3: NMS（使用 IOU 函数，标记 classId = -1 抑制）
    for (size_t i = 0; i < detectRects.size(); ++i) {
        if (detectRects[i].classId == -1)
            continue;

        const auto& box1 = detectRects[i];
        for (size_t j = i + 1; j < detectRects.size(); ++j) {
            if (detectRects[j].classId == -1)
                continue;

            const auto& box2 = detectRects[j];
            float iou = IOU(box1.xmin, box1.ymin, box1.xmax, box1.ymax,
                           box2.xmin, box2.ymin, box2.xmax, box2.ymax);
            if (iou > iouThreshold_) {
                detectRects[j].classId = -1;
            }
        }
    }

    // Step 4: 构造 Detection 结果 + 生成 mask 轮廓
    objects.clear();

    for (const auto& rect : detectRects) {
        if (rect.classId == -1)
            continue;

        Detection det;
        det.class_id = rect.classId;
        det.confidence = rect.score;
        det.box = cv::Rect(
            static_cast<int>(rect.xmin + 0.5f),
            static_cast<int>(rect.ymin + 0.5f),
            static_cast<int>((rect.xmax - rect.xmin) + 0.5f),
            static_cast<int>((rect.ymax - rect.ymin) + 0.5f));
        
        // Ensure class_id is within bounds before accessing colorPalette
        if (det.class_id >= 0 && det.class_id < static_cast<int>(colorPalette.size())) {
            det.color = colorPalette[det.class_id];
        } else {
            // Assign a default color if class_id is out of bounds
            det.color = cv::Scalar(128, 128, 128); // Gray
            NN_LOG_WARNING("Detected object with invalid class_id: %d. Assigning default color.", det.class_id);
        }
        
        det.className = classNames_[det.class_id];

        // 映射到 prototype 特征图的坐标
        int left = static_cast<int>(rect.xmin / modelW_ * protoWidth);
        int right = static_cast<int>(rect.xmax / modelW_ * protoWidth);
        int top = static_cast<int>(rect.ymin / modelH_ * protoHeight);
        int bottom = static_cast<int>(rect.ymax / modelH_ * protoHeight);

        left = std::max(0, std::min(left, static_cast<int>(protoWidth - 1)));
        right = std::max(0, std::min(right, static_cast<int>(protoWidth - 1)));
        top = std::max(0, std::min(top, static_cast<int>(protoHeight - 1)));
        bottom = std::max(0, std::min(bottom, static_cast<int>(protoHeight - 1)));

        if (left >= right || top >= bottom) {
            NN_LOG_INFO("Invalid bbox for mask [%d, %d, %d, %d]", left, top, right, bottom);
            objects.push_back(det);
            continue;
        }

        // 生成 mask
        cv::Mat segMask = cv::Mat::zeros(protoHeight, protoWidth, CV_32FC1);
        for (int h = top; h < bottom; ++h) {
            for (int w = left; w < right; ++w) {
                float val = 0.0f;
                int copyDim = std::min(32, static_cast<int>(protoChannels));
                for (int c = 0; c < copyDim; ++c) {
                    int idx = c * protoHeight * protoWidth + h * protoWidth + w;
                    // 使用实际输出张量大小而不是计算的protoSize
                    if (idx >= 0 && idx < outputs[0].attr.n_elems) {
                        val += rect.mask[c] * protoData[idx];
                    }
                }
                segMask.at<float>(h, w) = 1.0f / (1.0f + std::exp(-val)); // sigmoid
            }
        }

        // 放大到原图大小
        cv::Mat segMaskResized;
        cv::resize(segMask, segMaskResized, cv::Size(static_cast<int>(modelW_), static_cast<int>(modelH_)), 0, 0, cv::INTER_LINEAR);

        // 二值化
        cv::Mat segMask8U, binaryMask;
        segMaskResized.convertTo(segMask8U, CV_8U, 255.0);
        cv::threshold(segMask8U, binaryMask, 127, 255, cv::THRESH_BINARY);

        // 提取轮廓
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(binaryMask, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        if (!contours.empty()) {
            auto largest = std::max_element(contours.begin(), contours.end(),
                                           [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
                                               return cv::contourArea(a) < cv::contourArea(b);
                                           });
            det.segmentationPoints = *largest;
        }

        objects.push_back(det);
    }

    NN_LOG_DEBUG("Segment final detection count: %zu", objects.size());
    return true;
#endif
}

} // namespace tensorrt
} // namespace edge_infer