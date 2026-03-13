/**
 * @file detect_infer.h
 * @brief 目标检测推理类
 * @author AI Assistant
 * @date 2025
 */

#ifndef RKNN_BASE_INFER_H
#define RKNN_BASE_INFER_H

#include "backends/rknn/process/rag_preprocess.h"
#include "inference/infer_base.h"
#include "inference/engine.h"
#include <opencv2/opencv.hpp>
#include <memory>

/**
 * @brief RKNN 推理基类
 */
class RknnBase : public InferBase
{
public:
    // 新的构造函数（推荐使用）- 支持依赖注入
    RknnBase(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine);

    virtual ~RknnBase();

protected:

    /**
     * @brief 生成网格坐标
     * @return 网格坐标向量
     */
    std::vector<float> GenerateMeshgrid();

    /**
     * @brief 检测输入预处理
     * @param src 原始图像数据
     * @param dst 预处理后的输入张量
     * @return 是否处理成功
     */
    using InferBase::preprocess; // 使用基类的preprocess方法

    /**
     * @brief 检测输出后处理（NMS等）
     * @param outputs 推理输出张量
     * @param result 检测结果
     * @return 是否处理成功
     */
    virtual bool postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects) override = 0;

    /**
     * @brief 执行推理
     * @param img 输入图像
     * @param objects 输出检测结果
     * @return 是否推理成功
     */
    using InferBase::run; // 使用基类的run方法

protected:
    bool want_float_ = true; // 解码是否使用float格式
    std::vector<int32_t> out_zps_;
    std::vector<float> out_scales_;

    std::vector<float> meshgrid;
    int headNum;
    std::vector<int> strides;

private:
    /**
     * @brief 使用引擎初始化通用逻辑
     */
    void initializeWithEngine();
};

#endif // RKNN_BASE_INFER_H
