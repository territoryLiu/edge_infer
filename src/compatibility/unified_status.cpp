/**
 * @file unified_status.cpp
 * @brief 统一动态库状态码和异常处理实现
 * @author AI Assistant
 * @date 2025
 */

#include "unified_status.h"
#include <sstream>

namespace edge_infer {

UnifiedException::UnifiedException(UnifiedStatus status, const std::string& message)
    : status_(status), message_(message) {
    std::ostringstream oss;
    oss << "[" << getUnifiedStatusString(status) << "] " << message;
    full_message_ = oss.str();
}

const char* UnifiedException::what() const noexcept {
    return full_message_.c_str();
}

const char* getUnifiedStatusString(UnifiedStatus status) {
    switch (status) {
        case UnifiedStatus::SUCCESS:
            return "SUCCESS";
        case UnifiedStatus::BACKEND_NOT_AVAILABLE:
            return "BACKEND_NOT_AVAILABLE";
        case UnifiedStatus::MODEL_LOAD_FAILED:
            return "MODEL_LOAD_FAILED";
        case UnifiedStatus::INFERENCE_FAILED:
            return "INFERENCE_FAILED";
        case UnifiedStatus::INVALID_CONFIG:
            return "INVALID_CONFIG";
        case UnifiedStatus::MEMORY_ERROR:
            return "MEMORY_ERROR";
        case UnifiedStatus::INITIALIZATION_FAILED:
            return "INITIALIZATION_FAILED";
        case UnifiedStatus::INVALID_INPUT:
            return "INVALID_INPUT";
        case UnifiedStatus::INVALID_OUTPUT:
            return "INVALID_OUTPUT";
        case UnifiedStatus::RESOURCE_CLEANUP_FAILED:
            return "RESOURCE_CLEANUP_FAILED";
        case UnifiedStatus::BACKEND_SWITCH_FAILED:
            return "BACKEND_SWITCH_FAILED";
        case UnifiedStatus::OVERSIZE_PROCESSING_FAILED:
            return "OVERSIZE_PROCESSING_FAILED";
        case UnifiedStatus::MODEL_INVALID:
            return "MODEL_INVALID";
        case UnifiedStatus::ENGINE_NOT_INITIALIZED:
            return "ENGINE_NOT_INITIALIZED";
        case UnifiedStatus::CONTEXT_INIT_FAILED:
            return "CONTEXT_INIT_FAILED";
        case UnifiedStatus::DEVICE_ERROR:
            return "DEVICE_ERROR";
        case UnifiedStatus::INPUT_DATA_MISMATCH:
            return "INPUT_DATA_MISMATCH";
        case UnifiedStatus::OUTPUT_DATA_MISMATCH:
            return "OUTPUT_DATA_MISMATCH";
        case UnifiedStatus::RUNTIME_ERROR:
            return "RUNTIME_ERROR";
        case UnifiedStatus::UNKNOWN_ERROR:
            return "UNKNOWN_ERROR";
        default:
            return "UNKNOWN_STATUS";
    }
}

const char* getBackendTypeString(BackendType backend) {
    switch (backend) {
        case BackendType::AUTO:
            return "AUTO";
        case BackendType::RKNN:
            return "RKNN";
        case BackendType::ASCEND:
            return "ASCEND";
        case BackendType::TENSORRT:
            return "TENSORRT";
        default:
            return "UNKNOWN_BACKEND";
    }
}



} // namespace edge_infer