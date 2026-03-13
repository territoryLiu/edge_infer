/**
 * @file backend_factory.cpp
 * @brief 后端工厂类实现
 * @author AI Assistant
 * @date 2025
 */

// Include the header first to let the compiler know about the class and its namespace
#include "backend_factory.h"
#include "compatibility/logging.hpp"
#include "compatibility/unified_status.h"
#include <algorithm>

// 后端引擎头文件（根据编译配置条件包含）
#ifdef USE_TENSORRT
#include "backends/tensorrt/engine/tensorrt_engine.h"
#endif

#ifdef USE_RKNN
#include "backends/rknn/engine/rknn_engine.h"
#endif

#ifdef USE_ASCEND
#include "backends/ascend/engine/ascend_engine.h"
#endif

std::shared_ptr<InferenceEngine> BackendFactory::createInferenceEngine(
    BackendType backend, const std::string& model_path) {
    
    switch (backend) {
#ifdef USE_TENSORRT
        case BackendType::TENSORRT:
            return createTensorRTEngine(model_path);
#endif

#ifdef USE_RKNN
        case BackendType::RKNN:
            return createRKInferenceEngine(model_path);
#endif

#ifdef USE_ASCEND
        case BackendType::ASCEND:
            return createAscendEngine(model_path);
#endif

        default:
            NN_LOG_ERROR("Unsupported backend type: %d", static_cast<int>(backend));
            throw UnifiedException(UnifiedStatus::UNKNOWN_ERROR, "Unsupported backend type");
    }
}

std::shared_ptr<InferenceEngine> BackendFactory::createAutoBackend(
    const std::string& model_path) {
    
    BackendType backend = detectBestBackend();
    return createInferenceEngine(backend, model_path);
}

std::vector<BackendType> BackendFactory::getAvailableBackends() {
    std::vector<BackendType> backends;
    
#ifdef USE_TENSORRT
    backends.push_back(BackendType::TENSORRT);
#endif

#ifdef USE_RKNN
    backends.push_back(BackendType::RKNN);
#endif

#ifdef USE_ASCEND
    backends.push_back(BackendType::ASCEND);
#endif

    return backends;
}

bool BackendFactory::isBackendAvailable(BackendType backend) {
    std::vector<BackendType> available = getAvailableBackends();
    return std::find(available.begin(), available.end(), backend) != available.end();
}

std::shared_ptr<InferenceEngine> BackendFactory::createRKInferenceEngine(const std::string& model_path) {
#ifdef USE_RKNN
    NN_LOG_INFO("Creating RKNN engine with model path: %s", model_path.c_str());
    // 创建 RKNN 引擎实例
    auto engine = std::make_shared<RKEngine>();
    auto status = engine->LoadModelFile(model_path.c_str());
    if (status != UnifiedStatus::SUCCESS) {
        NN_LOG_ERROR("Failed to load RKNN model: %s", model_path.c_str());
        throw UnifiedException(UnifiedStatus::UNKNOWN_ERROR, "Failed to load RKNN model");
    }
    return engine;
#else
    NN_LOG_ERROR("RKNN backend is not enabled");
    throw UnifiedException(UnifiedStatus::UNKNOWN_ERROR, "RKNN backend is not enabled");
#endif
}

std::shared_ptr<InferenceEngine> BackendFactory::createTensorRTEngine(const std::string& model_path) {
#ifdef USE_TENSORRT
    // 创建 TensorRT 引擎实例
    auto engine = std::make_shared<tensorrt::TensorRTEngine>();
    auto status = engine->LoadModelFile(model_path.c_str());
    if (status != UnifiedStatus::SUCCESS) {
        NN_LOG_ERROR("Failed to load TensorRT model: %s", model_path.c_str());
        throw UnifiedException(UnifiedStatus::UNKNOWN_ERROR, "Failed to load TensorRT model");
    }
    return engine;
#else
    NN_LOG_ERROR("TensorRT backend is not enabled");
    throw UnifiedException(UnifiedStatus::UNKNOWN_ERROR, "TensorRT backend is not enabled");
#endif
}

std::shared_ptr<InferenceEngine> BackendFactory::createAscendEngine(const std::string& model_path) {
#ifdef USE_ASCEND
    // 创建 Ascend 引擎实例
    auto engine = std::make_shared<ascend::AscendEngine>();
    auto status = engine->LoadModelFile(model_path.c_str());
    if (status != UnifiedStatus::SUCCESS) {
        NN_LOG_ERROR("Failed to load Ascend model: %s", model_path.c_str());
        throw UnifiedException(UnifiedStatus::UNKNOWN_ERROR, "Failed to load Ascend model");
    }
    return engine;
#else
    NN_LOG_ERROR("Ascend backend is not enabled");
    throw UnifiedException(UnifiedStatus::UNKNOWN_ERROR, "Ascend backend is not enabled");
#endif
}

BackendType BackendFactory::detectBestBackend() {
    std::vector<BackendType> available = getAvailableBackends();
    
    // 优先级顺序：RKNN > TensorRT > Ascend
    if (std::find(available.begin(), available.end(), BackendType::RKNN) != available.end()) {
        return BackendType::RKNN;
    }
    
    if (std::find(available.begin(), available.end(), BackendType::TENSORRT) != available.end()) {
        return BackendType::TENSORRT;
    }
    
    if (std::find(available.begin(), available.end(), BackendType::ASCEND) != available.end()) {
        return BackendType::ASCEND;
    }
    
    NN_LOG_ERROR("No available backend found");
    throw UnifiedException(UnifiedStatus::UNKNOWN_ERROR, "No available backend found");
}