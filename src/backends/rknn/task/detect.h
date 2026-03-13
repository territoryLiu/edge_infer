/**
 * @file detect_infer.h
 * @brief 目标检测推理类
 * @author AI Assistant
 * @date 2025
 */

#ifndef RKNN_DETECT_INFER_H
#define RKNN_DETECT_INFER_H

#include "backends/rknn/task/base.h"
#include "backends/rknn/process/rag_preprocess.h"
#include <opencv2/opencv.hpp>


/**
 * @brief 目标检测推理类
 */
class RKNNDetectInfer : public RknnBase
{
public:
    /**
     * @brief 新的构造函数（推荐使用）- 支持依赖注入
     * @param config 统一配置对象
     * @param engine 推理引擎实例
     */
    RKNNDetectInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine);
    
    virtual ~RKNNDetectInfer() = default;

protected:

    /**
     * @brief 检测输出后处理（NMS等）
     * @param outputs 推理输出张量
     * @param result 检测结果
     * @return 是否处理成功
     */
    bool postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects) override;

private:
    /**
     * @brief 获取检测结果
     * @param pBlob 输出张量数组
     * @param DetectiontRects 检测框结果
     * @param objects 检测对象结果
     * @param class_num 类别数量
     * @return 处理结果
     */
    bool GetDetectionResult(float **pBlob, std::vector<Detection> &objects);

    typedef struct
    {
        float xmin;
        float ymin;
        float xmax;
        float ymax;
        float score;
        int classId;
    } DetectRect;
};

#endif // RKNN_DETECT_INFER_H