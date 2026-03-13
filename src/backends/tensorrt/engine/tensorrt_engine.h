/**
 * @file tensorrt_engine.h
 * @brief TensorRT推理引擎实现
 * @author AI Assistant
 * @date 2025
 */

#pragma once

#include <memory>
#include <vector>
#include <string>
#include <fstream>

// TensorRT includes
#include <NvInfer.h>
#include <NvInferRuntime.h>

// CUDA includes
#include <cuda_runtime.h>

// Core includes
#include "compatibility/unified_status.h"
#include "compatibility/unified_type.h"
#include "compatibility/logging.hpp"
#include "inference/engine.h"

namespace edge_infer {
namespace tensorrt {

/**
 * @brief TensorRT Logger类
 * 
 * 实现TensorRT的ILogger接口，用于处理TensorRT的日志输出
 * 使用单例模式确保整个应用程序使用同一个logger实例
 */
class TensorRTLogger : public nvinfer1::ILogger {
public:
    static std::shared_ptr<TensorRTLogger> getInstance() {
        static std::shared_ptr<TensorRTLogger> instance = std::shared_ptr<TensorRTLogger>(new TensorRTLogger());
        return instance;
    }
    
    void log(Severity severity, const char* msg) noexcept override {
        switch (severity) {
            case Severity::kINTERNAL_ERROR:
            case Severity::kERROR:
                NN_LOG_ERROR("TensorRT: %s", msg);
                break;
            case Severity::kWARNING:
                NN_LOG_WARNING("TensorRT: %s", msg);
                break;
            case Severity::kINFO:
                NN_LOG_INFO("TensorRT: %s", msg);
                break;
            case Severity::kVERBOSE:
                NN_LOG_DEBUG("TensorRT: %s", msg);
                break;
        }
    }

private:
    TensorRTLogger() = default;  // 私有构造函数，防止直接实例化
};

class TensorRTEngine : public InferenceEngine
{
public:
    /**
     * @brief 构造函数
     */
    TensorRTEngine();
    
    /**
     * @brief 析构函数
     */
    ~TensorRTEngine() override;
    
    /**
     * @brief 加载模型文件
     * @param modelPath 模型文件路径（.engine文件）
     * @return 推理状态码
     */
    edge_infer::UnifiedStatus LoadModelFile(const char* modelPath) override;
    
    /**
     * @brief 获取输入张量的维度信息
     * @return 输入张量维度列表
     */
    const std::vector<tensor_attr_s> &GetInputShapes() override;
    
    /**
     * @brief 获取输出张量的维度信息
     * @return 输出张量维度列表
     */
    const std::vector<tensor_attr_s> &GetOutputShapes() override;
    
    /**
     * @brief 执行推理
     * @param inputs 输入张量数据列表
     * @param outputs 输出张量数据列表
     * @param want_float 是否需要浮点输出
     * @return 推理状态码
     */
    edge_infer::UnifiedStatus Run(std::vector<tensor_data_s>& inputs, 
                                 std::vector<tensor_data_s>& outputs, 
                                 bool want_float = true) override;
    
    /**
     * @brief 获取后端类型
     * @return 后端类型
     */
    edge_infer::BackendType getBackendType() const override;
    
    /**
     * @brief 检查引擎是否已初始化
     * @return true表示已初始化，false表示未初始化
     */
    bool isInitialized() const override;
    
private:
    /**
     * @brief 初始化CUDA环境
     * @return 是否成功
     */
    bool initializeCuda();
    
    /**
     * @brief 分配GPU内存绑定
     * @return 是否成功
     */
    bool allocateBindings();
    
    /**
     * @brief 释放GPU内存绑定
     */
    void deallocateBindings();
    
    /**
     * @brief 将TensorRT数据类型转换为tensor_datatype_e
     * @param trt_type TensorRT数据类型
     * @return tensor数据类型
     */
    tensor_datatype_e convertTensorRTDataType(nvinfer1::DataType trt_type);
    
    /**
     * @brief 获取数据类型的字节大小
     * @param data_type 数据类型
     * @return 字节大小
     */
    size_t getDataTypeSize(nvinfer1::DataType data_type);

private:
    // TensorRT对象
    std::shared_ptr<TensorRTLogger> logger_;                    ///< TensorRT日志器
    std::shared_ptr<nvinfer1::IRuntime> runtime_;              ///< TensorRT运行时
    std::shared_ptr<nvinfer1::ICudaEngine> engine_;            ///< TensorRT引擎
    std::shared_ptr<nvinfer1::IExecutionContext> context_;     ///< TensorRT执行上下文
    
    // CUDA对象
    cudaStream_t stream_;                                       ///< CUDA流
    std::vector<void*> bindings_;                              ///< GPU内存绑定
    std::vector<size_t> binding_sizes_;                        ///< 绑定内存大小
    
    // 状态信息
    bool initialized_;                                          ///< 是否已初始化
    int num_inputs_;                                           ///< 输入数量
    int num_outputs_;                                          ///< 输出数量
    std::vector<tensor_attr_s> input_attrs_;                   ///< 输入属性缓存
    std::vector<tensor_attr_s> output_attrs_;                  ///< 输出属性缓存
};

} // namespace tensorrt
} // namespace edge_infer

// 移除工厂函数声明