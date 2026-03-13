/**
 * @file task_type.h
 * @brief 推理任务类型枚举定义
 * @author AI Assistant
 * @date 2025
 */

#ifndef TASK_TYPE_H
#define TASK_TYPE_H

#include <string>
#include <algorithm>
#include <stdexcept>

namespace edge_infer {

/**
 * @brief 推理任务类型枚举
 */
enum class TaskType
{
    CLASSIFY,
    DETECT,
    SEGMENT,
    KEYPOINT
};

// 字符串转枚举
inline TaskType stringToTaskType(const std::string& str) {
    std::string lower = str;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

    if (lower == "classify")
        return TaskType::CLASSIFY;
    if (lower == "detection")
        return TaskType::DETECT;
    if (lower == "segmentation")
        return TaskType::SEGMENT;
    if (lower == "keypoint")
        return TaskType::KEYPOINT;

    throw std::invalid_argument("Unknown task type: " + str);
}

// 枚举转字符串
inline std::string taskTypeToString(TaskType type) {
    switch (type) {
        case TaskType::CLASSIFY:
            return "classify";
        case TaskType::DETECT:
            return "detection";
        case TaskType::SEGMENT:
            return "segmentation";
        case TaskType::KEYPOINT:
            return "keypoint";
        default:
            return "unknown";
    }
}

} // namespace edge_infer

#endif // TASK_TYPE_H