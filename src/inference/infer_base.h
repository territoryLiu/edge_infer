/**
 * @file infer_base.h
 * @brief 推理基类定义（包含引擎初始化、推理流程、前后处理）
 * @author AI Assistant
 * @date 2025
 */

#ifndef INFER_BASE_H
#define INFER_BASE_H

#include <vector>
#include <memory>
#include <string>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <opencv2/opencv.hpp>

// Core includes
#include "compatibility/unified_type.h"
#include "compatibility/unified_status.h"
#include "compatibility/unified_config.h"
#include "compatibility/logging.hpp"
#include "compatibility/unified_result.h"
#include "inference/engine.h"
#include "inference/task_type.h"

// Forward declaration to avoid circular dependency
namespace edge_infer {
    enum class BackendType;
    enum class UnifiedStatus;
}

struct LetterBoxInfo
{
    bool hor;
    int pad;
};

/**
 * @brief 推理基类
 *
 * 封装完整推理流程：
 * - 初始化引擎
 * - 输入预处理
 * - 执行推理
 * - 输出后处理
 */
class InferBase
{
public:
    explicit InferBase(const edge_infer::UnifiedConfig& config);
    explicit InferBase(const edge_infer::UnifiedConfig& config, edge_infer::BackendType backend);
    virtual ~InferBase();

    /**
     * @brief 执行推理（通用入口）
     * @param inputData 输入数据（图像等）
     * @param outputData 输出结果（根据不同任务返回不同类型）
     * @return 是否推理成功
     */
    virtual bool run(const cv::Mat &img, std::vector<Detection> &objects);
    
    /**
     * @brief 获取后端类型
     * @return 后端类型
     */
    edge_infer::BackendType getBackendType() const { return backend_type_; }

protected:
    /**
     * @brief 输入预处理（由子类实现）
     * @param img 原始输入数据
     * @param image_letterbox 预处理后的图像（可选输出）
     * @return 是否处理成功
     */
    virtual bool preprocess(const cv::Mat &img, cv::Mat &image_letterbox);

    /**
     * @brief 输出后处理（由子类根据任务类型实现）
     * @param outputs 推理输出张量
     * @param result 处理后的结果
     * @return 是否处理成功
     */
    virtual bool postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects) = 0;

    void letterbox_decode_unified(std::vector<Detection> &objects, bool hor, int pad);
    
    
    
    

protected:
    TaskType taskType_;     ///< 当前任务类型
    bool initialized_;      ///< 是否已初始化
    edge_infer::UnifiedConfig model_config_;
    edge_infer::BackendType backend_type_; ///< 后端类型

    std::shared_ptr<InferenceEngine> engine_; ///< 推理引擎

    tensor_data_s input_tensor_;
    std::vector<tensor_data_s> output_tensors_;

    int modelW_;
    int modelH_;
    float confThreshold_;
    float iouThreshold_;
    int class_num_;
    int origin_w;
    int origin_h;
    std::vector<std::string> classNames_;
    std::vector<std::vector<int>> mapSize; ///< 模型输出尺寸映射
    TaskType model_task_;
    LetterBoxInfo letterBoxInfo_;
    
    // 通用预处理参数
    float mean_[3];         ///< 均值
    float std_[3];          ///< 标准差
};

#endif // INFER_BASE_H