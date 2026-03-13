/** 
 * @file task_factory.h
 * @brief 任务工厂类定义（重构版）
 * 
 * 重构后的任务工厂作为任务类型调度层，负责统一同一模型的不同任务。
 * 实现内部调度逻辑：先调用 BackendFactory 创建引擎，再直接创建 YOLOv8 模型适配器。
 * 
 * @author AI Assistant
 * @date 2025
 */

#ifndef TASK_FACTORY_H
#define TASK_FACTORY_H

#include <memory>
#include <vector>
#include <string>
#include "compatibility/unified_config.h"
#include "inference/infer_base.h"
#include "inference/task_type.h"
#include "inference/engine.h"

namespace edge_infer {

/**
 * @brief 任务工厂类（重构版）
 * 
 * 任务类型调度层，统一同一模型的不同任务（如YOLOv8的检测和分割）。
 * 负责协调 BackendFactory 和模型适配器创建，提供统一的任务创建入口。
 * 
 * 职责：
 * - 提供统一的任务创建入口接口
 * - 内部依次调用 BackendFactory 和创建 YOLOv8 模型适配器
 * - 根据任务类型选择具体的任务实现
 * - 保留所有现有的辅助函数以确保接口兼容性
 */
class TaskFactory {
public:
    /**
     * @brief 创建推理任务（主入口）
     * 
     * 统一的任务创建入口，内部依次调用 BackendFactory 和创建 YOLOv8 模型适配器。
     * 根据任务类型（检测、分割、分类）选择具体的任务实现。
     * 
     * @param task_type 任务类型（检测、分割、分类）
     * @param backend 后端类型
     * @param config 模型配置
     * @return 推理任务智能指针
     * @throws UnifiedException 创建失败时抛出异常
     */
    static std::unique_ptr<InferBase> createTask(
        TaskType task_type,
        BackendType backend,
        UnifiedConfig& config
    );
    
    /**
     * @brief 从配置创建推理任务
     * 
     * 从配置中推断任务类型，然后创建对应的推理任务。
     * 
     * @param backend 后端类型
     * @param config 模型配置
     * @return 推理任务智能指针
     * @throws UnifiedException 创建失败时抛出异常
     */
    static std::unique_ptr<InferBase> createTaskFromConfig(
        BackendType backend,
        UnifiedConfig& config
    );
    
    /**
     * @brief 将字符串转换为任务类型枚举
     * @param task_str 任务类型字符串
     * @return 任务类型枚举
     * @throws UnifiedException 无效任务类型时抛出异常
     */
    static TaskType stringToTaskType(const std::string& task_str);
    
    /**
     * @brief 将任务类型枚举转换为字符串
     * @param task_type 任务类型枚举
     * @return 任务类型字符串
     */
    static std::string taskTypeToString(TaskType task_type);
    
    /**
     * @brief 获取指定后端支持的任务类型列表
     * @param backend 后端类型
     * @return 支持的任务类型列表
     */
    static std::vector<TaskType> getSupportedTasks(BackendType backend);

private:
    /**
     * @brief 内部创建逻辑
     * 
     * 实现具体的任务创建逻辑：
     * 1. 调用 BackendFactory 创建推理引擎
     * 2. 直接创建 YOLOv8 模型适配器
     * 
     * @param task_type 任务类型
     * @param backend 后端类型
     * @param config 模型配置
     * @return 推理任务智能指针
     * @throws UnifiedException 创建失败时抛出异常
     */
    static std::unique_ptr<InferBase> createTaskInternal(
        TaskType task_type,
        BackendType backend,
        UnifiedConfig& config
    );
    
    /**
     * @brief 从模型配置推断任务类型
     * 
     * 从配置的 model_task 字段推断任务类型。
     * 
     * @param config 模型配置
     * @return 推断的任务类型
     * @throws UnifiedException 无法推断任务类型时抛出异常
     */
    static TaskType inferTaskTypeFromConfig(const UnifiedConfig& config);
    
    /**
     * @brief 创建 YOLOv8 模型适配器
     * 
     * 根据任务类型创建对应的 YOLOv8 模型适配器。
     * 支持检测和分割任务。
     * 
     * @param task_type 任务类型
     * @param config 模型配置
     * @param engine 推理引擎实例
     * @return YOLOv8 模型适配器智能指针
     * @throws UnifiedException 创建失败时抛出异常
     */
    static std::unique_ptr<InferBase> createYoloV8Model(
        TaskType task_type,
        const UnifiedConfig& config, 
        std::shared_ptr<InferenceEngine> engine
    );
};

} // namespace edge_infer

#endif // TASK_FACTORY_H