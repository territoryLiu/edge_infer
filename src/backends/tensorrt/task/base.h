/**
 * @file base.h
 * @brief TensorRT 任务基类定义
 * @author AI Assistant
 * @date 2025
 */

#pragma once

#include <memory>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>

// CUDA includes
#include <cuda_runtime.h>

// Core includes
#include "inference/infer_base.h"
#include "compatibility/unified_config.h"
#include "compatibility/unified_type.h"
#include "compatibility/unified_status.h"
#include "compatibility/logging.hpp"
#include "backends/tensorrt/engine/tensorrt_engine.h"
#include "inference/engine.h"

// Conditional includes based on USE_CUDA_PROCESS
#ifdef USE_CUDA_PROCESS
#include "backends/tensorrt/process/cuda_preprocess.h"
#include "backends/tensorrt/process/cuda_postprocess.h"

// Constants for detection processing
const int NUM_BOX_ELEMENT = 8; // left, top, right, bottom, confidence, class, keepflag, row_index
const int MAX_IMAGE_BOXES = 1024;
#else
// CPU 处理的实现已移至 task 目录下的对应文件中
// 这里不再需要包含 cpu_preprocess.h
// 但我们需要定义一些在 cuda_preprocess.h 中的类型和常量
// 以便在 CPU 模式下也能编译

// 定义 NormConfig 和 AffineMatrix 结构体（从 cuda_preprocess.h 复制）
enum class NormType {
    NONE = 0,
    MEAN_STD = 1,    // (x * alpha - mean) / std
    ALPHA_BETA = 2   // x * alpha + beta
};

enum class ChannelType {
    NONE = 0,
    SWAP_RB = 1      // Swap R and B channels (RGB <-> BGR)
};

struct NormConfig {
    float mean[3];
    float std[3];
    float alpha, beta;
    NormType type;
    ChannelType channel_type;

    // Factory methods for common configurations
    static NormConfig mean_std(const float mean[3], const float std[3], 
                              float alpha = 1.0f / 255.0f, 
                              ChannelType channel_type = ChannelType::NONE) {
        NormConfig config;
        config.type = NormType::MEAN_STD;
        config.alpha = alpha;
        config.channel_type = channel_type;
        memcpy(config.mean, mean, sizeof(config.mean));
        memcpy(config.std, std, sizeof(config.std));
        return config;
    }
    
    static NormConfig alpha_beta(float alpha, float beta = 0.0f, 
                                ChannelType channel_type = ChannelType::NONE) {
        NormConfig config;
        config.type = NormType::ALPHA_BETA;
        config.alpha = alpha;
        config.beta = beta;
        config.channel_type = channel_type;
        return config;
    }
    
    static NormConfig none() {
        NormConfig config;
        config.type = NormType::NONE;
        config.channel_type = ChannelType::NONE;
        return config;
    }
};

struct AffineMatrix {
    float i2d[6]; // image to dst(network), 2x3 matrix
    float d2i[6]; // dst to image, 2x3 matrix

    /**
     * Compute affine transformation matrices for letterbox scaling
     * @param from Source image dimensions (width, height)
     * @param to Target dimensions (width, height)
     */
    void compute(const std::pair<int, int>& from, const std::pair<int, int>& to);
};

#endif

// Bring UnifiedConfig into scope for consistency with other backends

// Bring UnifiedConfig into scope for consistency with other backends
using edge_infer::UnifiedConfig;

namespace edge_infer {
namespace tensorrt {

/**
 * @brief TensorRT 任务基类
 * 
 * 继承自 InferBase，提供 TensorRT 后端的通用功能
 * 参考 RknnBase 的实现模式，确保架构一致性
 */
class TensorRTBase : public InferBase {
public:
    // 新的构造函数（推荐使用）- 支持依赖注入
    TensorRTBase(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine);
    
    /**
     * @brief 析构函数
     */
    virtual ~TensorRTBase();

protected:
    /**
     * @brief 输入预处理（使用 CUDA 加速）
     * @param img 原始图像
     * @param image_letterbox 预处理后的图像
     * @return 是否处理成功
     */
    bool preprocess(const cv::Mat& img, cv::Mat& image_letterbox) override;
    
    /**
     * @brief 输出后处理（由子类实现）
     * @param outputs 推理输出张量
     * @param objects 检测结果
     * @return 是否处理成功
     */
    bool postprocess(const std::vector<tensor_data_s>& outputs, 
                    std::vector<Detection>& objects) override = 0;

private:
    /**
     * @brief 初始化 CUDA 缓冲区
     * @return 是否成功
     */
    bool initializeCudaBuffers();
    
    /**
     * @brief 清理 CUDA 缓冲区
     */
    void cleanupCudaBuffers();
    
    /**
     * @brief 设置归一化配置
     * @return 是否成功
     */
    bool setupNormalization();
    
    /**
     * @brief 使用引擎初始化通用逻辑
     */
    void initializeWithEngine();

protected:
    // CUDA 相关成员
    cudaStream_t cuda_stream_;                          ///< CUDA 流
    uint8_t* gpu_input_image_;                         ///< GPU 输入图像缓冲区
    float* gpu_input_tensor_;                          ///< GPU 输入张量缓冲区
    float* gpu_affine_matrix_;                         ///< GPU 仿射变换矩阵
    
    // 预处理配置
    NormConfig norm_config_;                           ///< 归一化配置
    AffineMatrix affine_matrix_;                       ///< 仿射变换矩阵
    
    // 缓冲区大小
    size_t input_image_size_;                          ///< 输入图像大小
    size_t input_tensor_size_;                         ///< 输入张量大小
    
    // 状态标志
    bool cuda_initialized_;                            ///< CUDA 是否已初始化
    bool buffers_allocated_;                           ///< 缓冲区是否已分配
    
    // TensorRT 引擎
    std::shared_ptr<TensorRTEngine> tensorrt_engine_;  ///< TensorRT 引擎实例
};

} // namespace tensorrt
} // namespace edge_infer