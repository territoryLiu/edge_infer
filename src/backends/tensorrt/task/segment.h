/**
 * @file segment.h
 * @brief TensorRT实例分割推理类
 * @author AI Assistant
 * @date 2025
 */

#pragma once

#include "base.h"
#ifdef USE_CUDA_PROCESS
#include "process/cuda_postprocess.h"
#endif
#include <opencv2/opencv.hpp>
#include <memory>
#include <vector>

namespace edge_infer {
namespace tensorrt {

/**
 * @brief TensorRT实例分割推理类
 * 
 * 继承自TensorRTBase，实现分割专用的后处理逻辑
 * 支持YOLOv8分割模型的输出解析，使用CUDA加速
 */
class TensorRTSegmentInfer : public TensorRTBase {
public:
    /**
     * @brief 新的构造函数（推荐使用）- 支持依赖注入
     * @param config 统一配置对象
     * @param engine 推理引擎实例
     */
    TensorRTSegmentInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine);
    
    /**
     * @brief 析构函数
     */
    virtual ~TensorRTSegmentInfer();

protected:
    /**
     * @brief 分割专用的后处理逻辑
     * @param outputs 推理输出张量
     * @param objects 分割结果
     * @return 是否处理成功
     */
    bool postprocess(const std::vector<tensor_data_s>& outputs, 
                    std::vector<Detection>& objects) override;

private:
    /**
     * @brief 分割结构体定义
     */
    typedef struct {
        float xmin;
        float ymin;
        float xmax;
        float ymax;
        float score;
        int classId;
        float mask[32];
    } SegmentRect;

    // 分割相关参数
    int mask_seg_w_ = 160;
    int mask_seg_h_ = 160;
    int maskNum_ = 32;
};

} // namespace tensorrt
} // namespace edge_infer