/**
 * @file backend_factory.h
 * @brief 后端工厂类定义
 * 
 * 本文件定义了后端工厂类，负责创建不同硬件后端的推理引擎。
 * 支持 RKNN、TensorRT、Ascend 等多种硬件后端，并提供自动选择功能。
 */

#ifndef BACKEND_FACTORY_H
#define BACKEND_FACTORY_H

#include <memory>
#include <vector>
#include <string>

#include "inference/engine.h"
#include "compatibility/unified_status.h"

using namespace edge_infer;

/**
 * @brief 后端工厂类
 * 
 * BackendFactory 负责创建不同硬件后端的推理引擎实例。
 * 它封装了后端选择逻辑，支持自动检测和手动指定后端类型。
 * 
 * 职责：
 * - 根据 BackendType 创建对应的推理引擎
 * - 自动选择最适合的可用后端
 * - 检测后端可用性
 * - 提供统一的错误处理机制
 */
class BackendFactory {
public:
    /**
     * @brief 创建推理引擎
     * 
     * 根据指定的后端类型和模型路径创建推理引擎实例。
     * 
     * @param backend 后端类型（RKNN、TensorRT、Ascend）
     * @param model_path 模型文件路径
     * @return 推理引擎智能指针
     * @throws UnifiedException 当后端不可用或创建失败时抛出异常
     */
    static std::shared_ptr<InferenceEngine> createInferenceEngine(
        BackendType backend, 
        const std::string& model_path
    );
    
    /**
     * @brief 自动选择最佳后端并创建推理引擎
     * 
     * 根据当前系统环境和编译配置，自动选择最适合的可用后端。
     * 优先级顺序：RKNN > TensorRT > Ascend
     * 
     * @param model_path 模型文件路径
     * @return 推理引擎智能指针
     * @throws UnifiedException 当没有可用后端或创建失败时抛出异常
     */
    static std::shared_ptr<InferenceEngine> createAutoBackend(
        const std::string& model_path
    );
    
    /**
     * @brief 获取可用的后端列表
     * 
     * 返回当前编译配置下所有可用的后端类型。
     * 
     * @return 可用后端类型列表
     */
    static std::vector<BackendType> getAvailableBackends();
    
    /**
     * @brief 检查指定后端是否可用
     * 
     * 检查指定的后端类型是否在当前编译配置下可用。
     * 
     * @param backend 后端类型
     * @return true 表示可用，false 表示不可用
     */
    static bool isBackendAvailable(BackendType backend);

private:
    /**
     * @brief 创建 RKNN 推理引擎
     * @param model_path 模型文件路径
     * @return RKNN 推理引擎智能指针
     * @throws UnifiedException 创建失败时抛出异常
     */
    static std::shared_ptr<InferenceEngine> createRKInferenceEngine(const std::string& model_path);
    
    /**
     * @brief 创建 TensorRT 推理引擎
     * @param model_path 模型文件路径
     * @return TensorRT 推理引擎智能指针
     * @throws UnifiedException 创建失败时抛出异常
     */
    static std::shared_ptr<InferenceEngine> createTensorRTEngine(const std::string& model_path);
    
    /**
     * @brief 创建 Ascend 推理引擎
     * @param model_path 模型文件路径
     * @return Ascend 推理引擎智能指针
     * @throws UnifiedException 创建失败时抛出异常
     */
    static std::shared_ptr<InferenceEngine> createAscendEngine(const std::string& model_path);
    
    /**
     * @brief 检测最佳可用后端
     * 
     * 根据编译配置和系统环境，自动检测最佳的可用后端。
     * 
     * @return 最佳后端类型
     * @throws UnifiedException 当没有可用后端时抛出异常
     */
    static BackendType detectBestBackend();
};

#endif // BACKEND_FACTORY_H