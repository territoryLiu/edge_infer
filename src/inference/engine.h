/**
 * @file engine.h
 * @brief 推理引擎抽象接口定义
 * 
 * 本文件定义了统一的推理引擎接口，封装不同硬件后端的推理引擎，
 * 提供统一的模型加载、推理执行等核心功能。
 */

#ifndef RK3588_DEMO_ENGINE_H
#define RK3588_DEMO_ENGINE_H

#include "compatibility/unified_type.h"
#include "compatibility/unified_status.h"

#include <vector>
#include <memory>

using namespace edge_infer;

/**
 * @brief 推理引擎抽象接口
 * 
 * InferenceEngine 是所有硬件后端推理引擎的统一抽象接口。
 * 它封装了不同硬件平台（RKNN、TensorRT、Ascend等）的推理引擎，
 * 提供统一的模型加载、张量信息获取和推理执行功能。
 * 
 * 职责边界：
 * - 负责模型文件的加载和初始化
 * - 提供输入输出张量的形状信息
 * - 执行推理计算
 * - 管理推理引擎的生命周期和状态
 * - 不负责模型的预处理和后处理逻辑
 * - 不负责业务逻辑和算法流程
 */
class InferenceEngine
{
public:
    /**
     * @brief 虚析构函数
     * 
     * 确保派生类能够正确释放资源
     */
    virtual ~InferenceEngine() = default;

    /**
     * @brief 加载模型文件
     * 
     * 从指定路径加载模型文件并初始化推理引擎。
     * 此方法应该完成模型的解析、内存分配和引擎初始化。
     * 
     * @param model_file 模型文件路径
     * @return UnifiedStatus 加载状态，SUCCESS表示成功
     */
    virtual UnifiedStatus LoadModelFile(const char *model_file) = 0;

    /**
     * @brief 获取输入张量属性
     * 
     * 返回模型所有输入张量的属性信息，包括形状、数据类型等。
     * 
     * @return 输入张量属性列表的常量引用
     */
    virtual const std::vector<tensor_attr_s> &GetInputShapes() = 0;

    /**
     * @brief 获取输出张量属性
     * 
     * 返回模型所有输出张量的属性信息，包括形状、数据类型等。
     * 
     * @return 输出张量属性列表的常量引用
     */
    virtual const std::vector<tensor_attr_s> &GetOutputShapes() = 0;

    /**
     * @brief 执行推理
     * 
     * 使用提供的输入张量执行模型推理，并将结果写入输出张量。
     * 
     * @param inputs 输入张量数据列表
     * @param outputs 输出张量数据列表（用于接收推理结果）
     * @param want_float 是否需要浮点数输出格式
     * @return UnifiedStatus 推理状态，SUCCESS表示成功
     */
    virtual UnifiedStatus Run(std::vector<tensor_data_s> &inputs, std::vector<tensor_data_s> &outputs, bool want_float) = 0;

    /**
     * @brief 获取后端类型
     * 
     * 返回当前推理引擎使用的硬件后端类型。
     * 
     * @return BackendType 后端类型枚举值
     */
    virtual BackendType getBackendType() const = 0;

    /**
     * @brief 检查引擎是否已初始化
     * 
     * 检查推理引擎是否已经成功加载模型并完成初始化。
     * 
     * @return true 表示已初始化，false 表示未初始化
     */
    virtual bool isInitialized() const = 0;
};

#endif 
