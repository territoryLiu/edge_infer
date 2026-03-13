/**
 * @file task_factory.cpp
 * @brief 任务工厂类实现（重构版）
 * 
 * 重构后的任务工厂作为任务类型调度层，负责统一同一模型的不同任务。
 * 实现内部调度逻辑：先调用 BackendFactory 创建引擎，再直接创建 YOLOv8 模型适配器。
 * 
 * @author AI Assistant
 * @date 2025
 */

#include "task_factory.h"
#include "backend_factory.h"
#include "inference/engine.h"
#include "compatibility/unified_config.h"
#include "compatibility/unified_status.h"
#include "compatibility/logging.hpp"

// 条件包含后端特定的任务实现
#ifdef USE_RKNN
#include "backends/rknn/task/detect.h"
#include "backends/rknn/task/segment.h"
#endif

#ifdef USE_ASCEND
#include "backends/ascend/task/detect.h"
#include "backends/ascend/task/segment.h"
#endif

#ifdef USE_TENSORRT
#include "backends/tensorrt/task/detect.h"
#include "backends/tensorrt/task/segment.h"
#endif

#include <algorithm>
#include <cctype>

namespace edge_infer {

std::unique_ptr<InferBase> TaskFactory::createTask(
    TaskType task_type,
    BackendType backend,
    UnifiedConfig& config
) {
    NN_LOG_INFO("Creating task: %s with backend: %s", 
                taskTypeToString(task_type).c_str(), 
                getBackendTypeString(backend));
    
    try {
        return createTaskInternal(task_type, backend, config);
    } catch (const UnifiedException&) {
        throw; // 重新抛出统一异常
    } catch (const std::exception& e) {
        throw UnifiedException(
            UnifiedStatus::UNKNOWN_ERROR,
            "Failed to create task: " + std::string(e.what())
        );
    }
}

std::unique_ptr<InferBase> TaskFactory::createTaskFromConfig(
    BackendType backend,
    UnifiedConfig& config
) {
    TaskType task_type = inferTaskTypeFromConfig(config);
    return createTask(task_type, backend, config);
}


TaskType TaskFactory::stringToTaskType(const std::string& task_str) {
    std::string lower_str = task_str;
    std::transform(lower_str.begin(), lower_str.end(), lower_str.begin(), ::tolower);
    
    if (lower_str == "detection" || lower_str == "detect") {
        return TaskType::DETECT;
    } else if (lower_str == "segmentation" || lower_str == "segment") {
        return TaskType::SEGMENT;
    } else if (lower_str == "classification" || lower_str == "classify") {
        return TaskType::CLASSIFY;
    } else if (lower_str == "keypoint") {
        return TaskType::KEYPOINT;
    } else {
        throw UnifiedException(
            UnifiedStatus::INVALID_CONFIG,
            "Unknown task type string: " + task_str
        );
    }
}

std::string TaskFactory::taskTypeToString(TaskType task_type) {
    switch (task_type) {
        case TaskType::DETECT:
            return "detection";
        case TaskType::SEGMENT:
            return "segmentation";
        case TaskType::CLASSIFY:
            return "classification";
        case TaskType::KEYPOINT:
            return "keypoint";
        default:
            return "unknown";
    }
}

std::unique_ptr<InferBase> TaskFactory::createTaskInternal(
    TaskType task_type,
    BackendType backend,
    UnifiedConfig& config
) {
    NN_LOG_INFO("Creating task internally: task_type=%d, backend=%d, model_path=%s", 
                static_cast<int>(task_type), static_cast<int>(backend), config.model_path.c_str());
    
    // 步骤1：调用 BackendFactory 初始化引擎
    NN_LOG_DEBUG("Step 1: Initializing engine with BackendFactory");
    std::shared_ptr<InferenceEngine> engine;
    
    try {
        engine = BackendFactory::createInferenceEngine(backend, config.model_path);
        if (!engine) {
            throw UnifiedException(
                UnifiedStatus::INITIALIZATION_FAILED,
                "BackendFactory returned null engine"
            );
        }
        NN_LOG_DEBUG("Successfully initialized engine");
    } catch (const UnifiedException& e) {
        NN_LOG_ERROR("UnifiedException caught: %s", e.what());
        throw;
    } catch (const std::exception& e) {
        NN_LOG_ERROR("std::exception caught: %s", e.what());
        throw UnifiedException(
            UnifiedStatus::INITIALIZATION_FAILED,
            "Failed to initialize engine: " + std::string(e.what())
        );
    }

    // 步骤2：根据任务类型创建模型适配器
    NN_LOG_DEBUG("Step 2: Creating model adapter based on task type");
    std::unique_ptr<InferBase> model_adapter;
    
    try {
        // 根据任务类型创建对应的适配器
        switch (task_type) {
            case TaskType::DETECT:
                // 检测任务，创建 YOLOv8 检测模型
                model_adapter = createYoloV8Model(task_type, config, engine);
                break;
            case TaskType::SEGMENT:
                // 分割任务，创建 YOLOv8 分割模型
                model_adapter = createYoloV8Model(task_type, config, engine);
                break;
            default:
                throw UnifiedException(
                    UnifiedStatus::INVALID_CONFIG,
                    "Unsupported task type: " + std::to_string(static_cast<int>(task_type))
                );
        }
        
        if (!model_adapter) {
            throw UnifiedException(
                UnifiedStatus::INITIALIZATION_FAILED,
                "Task factory returned null model adapter"
            );
        }
        NN_LOG_DEBUG("Successfully created model adapter");
    } catch (const UnifiedException&) {
        throw;
    } catch (const std::exception& e) {
        throw UnifiedException(
            UnifiedStatus::INITIALIZATION_FAILED,
            "Failed to create model adapter: " + std::string(e.what())
        );
    }
    
    NN_LOG_INFO("Successfully created task: %s with model: %s on backend: %s",
                taskTypeToString(task_type).c_str(),
                config.model_type.c_str(),
                getBackendTypeString(backend));
    
    return model_adapter;
}


TaskType TaskFactory::inferTaskTypeFromConfig(const UnifiedConfig& config) {
    try {
        return stringToTaskType(config.model_task);
    } catch (const UnifiedException&) {
        throw UnifiedException(
            UnifiedStatus::INVALID_CONFIG,
            "Cannot infer task type from model_task: " + config.model_task
        );
    }
}

std::vector<TaskType> TaskFactory::getSupportedTasks(BackendType backend) {
    std::vector<TaskType> supported_tasks;
    
    switch (backend) {
        case BackendType::RKNN:
#ifdef USE_RKNN
            supported_tasks.push_back(TaskType::DETECT);
            supported_tasks.push_back(TaskType::SEGMENT);
#endif
            break;
            
        case BackendType::ASCEND:
#ifdef USE_ASCEND
            supported_tasks.push_back(TaskType::DETECT);
            supported_tasks.push_back(TaskType::SEGMENT);
#endif
            break;
            
        case BackendType::TENSORRT:
#ifdef USE_TENSORRT
            supported_tasks.push_back(TaskType::DETECT);
            // TODO: Add SEGMENT when TensorRT segmentation is implemented
#endif
            break;
            
        default:
            // Unknown backend, return empty list
            break;
    }
    
    return supported_tasks;
}

std::unique_ptr<InferBase> TaskFactory::createYoloV8Model(
    TaskType task_type,
    const UnifiedConfig& config, 
    std::shared_ptr<InferenceEngine> engine
) {
    // 根据任务类型创建对应的 YOLOv8 模型适配器
    switch (task_type) {
        case TaskType::DETECT: {
#ifdef USE_RKNN
            if (engine->getBackendType() == BackendType::RKNN) {
                return std::make_unique<RKNNDetectInfer>(config, engine);
            }
#endif
#ifdef USE_ASCEND
            if (engine->getBackendType() == BackendType::ASCEND) {
                return std::make_unique<AscendDetectInfer>(config, engine);
            }
#endif
#ifdef USE_TENSORRT
            if (engine->getBackendType() == BackendType::TENSORRT) {
                return std::make_unique<tensorrt::TensorRTDetectInfer>(config, engine);
            }
#endif
            break;
        }
        case TaskType::SEGMENT: {
#ifdef USE_RKNN
            if (engine->getBackendType() == BackendType::RKNN) {
                return std::make_unique<RKNNSegmentInfer>(config, engine);
            }
#endif
#ifdef USE_ASCEND
            if (engine->getBackendType() == BackendType::ASCEND) {
                return std::make_unique<AscendSegmentInfer>(config, engine);
            }
#endif
#ifdef USE_TENSORRT
            if (engine->getBackendType() == BackendType::TENSORRT) {
                return std::make_unique<tensorrt::TensorRTSegmentInfer>(config, engine);
            }
#endif
            break;
        }
        default:
            throw UnifiedException(
                UnifiedStatus::INVALID_CONFIG,
                "YOLOv8 does not support task type: " + std::to_string(static_cast<int>(task_type))
            );
    }
    
    throw UnifiedException(
        UnifiedStatus::BACKEND_NOT_AVAILABLE,
        "YOLOv8 model is not supported on the current backend"
    );
}

} // namespace edge_infer