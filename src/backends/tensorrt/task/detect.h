/**
 * @file detect.h
 * @brief TensorRT检测任务接口
 * @author AI Assistant
 * @date 2025
 */

#pragma once

#include "base.h"
#ifdef USE_CUDA_PROCESS
#include "process/cuda_preprocess.h"
#include "process/cuda_postprocess.h"
#endif
// 包含YOLO相关的定义
#ifdef USE_CUDA_PROCESS
#include "process/cuda_postprocess.h"
#endif
#include <opencv2/opencv.hpp>
#include <memory>
#include <vector>
#include <chrono>

namespace edge_infer {
namespace tensorrt {

/**
 * @brief TensorRT检测任务实现类
 * 
 * 继承自TensorRTBase，实现检测专用的后处理逻辑
 * 支持多种YOLO模型格式的输出解析，使用CUDA加速
 */
class TensorRTDetectInfer : public TensorRTBase {
public:
    /**
     * @brief 新的构造函数（推荐使用）- 支持依赖注入
     * @param config 统一配置对象
     * @param engine 推理引擎实例
     */
    TensorRTDetectInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine);
    
    /**
     * @brief 析构函数
     */
    virtual ~TensorRTDetectInfer();

protected:
    /**
     * @brief 检测专用的后处理逻辑
     * @param outputs 推理输出张量
     * @param objects 检测结果
     * @return 是否处理成功
     */
    bool postprocess(const std::vector<tensor_data_s>& outputs, 
                    std::vector<Detection>& objects) override;
private:
    
    /**
     * @brief 分配检测专用的GPU缓冲区
     * @return 是否成功
     */
    bool allocateDetectionBuffers();
    
    /**
     * @brief 释放检测专用的GPU缓冲区
     */
    void deallocateDetectionBuffers();
    
    /**
     * @brief 将CUDA检测结果转换为Detection结构
     * @param cuda_output CUDA输出数组
     * @param objects 输出检测结果
     */
    void convertCudaDetections(float* cuda_output, std::vector<Detection>& objects);
    
    /**
     * @brief 获取检测结果（参考RKNN实现）
     * @param outputs 输出张量数组
     * @param objects 检测对象结果
     * @return 处理结果
     */
    bool getDetectionResult(const std::vector<tensor_data_s>& outputs, std::vector<Detection>& objects);

private:
    int max_boxes_;                             ///< 最大检测框数量
    
    // GPU检测专用缓冲区
    float* gpu_output_array_;                   ///< GPU输出检测数组
    float* cpu_output_array_;                   ///< CPU输出检测数组
    
    // 缓冲区大小
    size_t output_array_size_;                  ///< 输出数组大小
    
    // 状态标志
    bool detection_buffers_allocated_;          ///< 检测缓冲区是否已分配
};

} // namespace tensorrt
} // namespace edge_infer