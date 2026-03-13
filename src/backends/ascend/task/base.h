/**
 * @file base.h
 * @brief Ascend推理基础任务类
 * @author AI Assistant
 * @date 2025
 */

#ifndef ASCEND_BASE_INFER_H
#define ASCEND_BASE_INFER_H

#include "ascend/engine/ascend_engine.h"
#include "inference/engine.h"
#include <opencv2/opencv.hpp>
#include <memory>

/**
 * @brief Ascend推理基础类
 */
class AscendBase : public InferBase
{
public:
    // 新的构造函数（推荐使用）- 支持依赖注入
    AscendBase(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine);
    
    virtual ~AscendBase() = default;

public:
    /**
     * @brief 运行推理
     * @param img 输入图像
     * @param objects 检测结果
     * @return 是否运行成功
     */
    bool run(const cv::Mat &img, std::vector<Detection> &objects) override;

protected:

#ifdef ENABLE_AIPP
    /**
     * @brief 图像预处理
     * @param img 输入图像
     * @param image_letterbox 预处理后的图像
     * @return 是否处理成功
     */
    bool preprocess(const cv::Mat &img, cv::Mat &image_letterbox) override;
#endif // ENABLE_AIPP

    /**
     * @brief 推理后处理
     * @param outputs 推理输出张量
     * @param objects 检测结果
     * @return 是否处理成功
     */
    bool postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects) override;


    /**
     * @brief LetterBox解码
     * @param objects 检测对象
     * @param hor 是否水平填充
     * @param pad 填充大小
     */
    void letterbox_decode_unified(std::vector<Detection> &objects, bool hor, int pad);

private:
    bool InitInputTensor();
    bool InitDetectionOutput();
    bool InitSegmentationOutput();
    int CalculateTotalMapSize() const;
    
    /**
     * @brief 使用引擎初始化通用逻辑
     */
    void initializeWithEngine();
};

#endif // ASCEND_BASE_INFER_H