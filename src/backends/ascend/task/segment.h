/**
 * @file segment.h
 * @brief Ascend实例分割推理类
 * @author AI Assistant
 * @date 2025
 */

#ifndef ASCEND_SEGMENT_INFER_H
#define ASCEND_SEGMENT_INFER_H

#include "ascend/task/base.h"
#include "compatibility/unified_config.h"
#include <opencv2/opencv.hpp>

/**
 * @brief Ascend实例分割推理类
 */
class AscendSegmentInfer : public AscendBase
{
public:
    /**
     * @brief 新的构造函数（推荐使用）- 支持依赖注入
     * @param config 统一配置对象
     * @param engine 推理引擎实例
     */
    AscendSegmentInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine);
    
    virtual ~AscendSegmentInfer() = default;

protected:
    /**
     * @brief 分割输出后处理
     * @param outputs 推理输出张量
     * @param objects 分割结果
     * @return 是否处理成功
     */
    bool postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects) override;

private:
    /**
     * @brief 获取分割结果
     * @param pBlob 输出张量数组
     * @param objects 检测对象结果
     * @return 处理结果
     */
    bool GetSegmentResult(float **pBlob, std::vector<Detection> &objects);

    typedef struct
    {
        float xmin;
        float ymin;
        float xmax;
        float ymax;
        float score;
        int classId;
        float mask[32];
    } SegmentRect;

    int mask_seg_w_ = 160;
    int mask_seg_h_ = 160;
    int maskNum_ = 32;
};

#endif // ASCEND_SEGMENT_INFER_H