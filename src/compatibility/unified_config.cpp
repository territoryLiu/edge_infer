/**
 * @file unified_config.cpp
 * @brief 统一动态库配置结构实现
 * @author AI Assistant
 * @date 2025
 */

#include "unified_config.h"
#include <fstream>
#include <algorithm>
#include <cctype>
#include "compatibility/logging.hpp"

namespace edge_infer {

// FilterParams 实现
FilterParams::FilterParams(const nlohmann::json& json_obj) {
    if (json_obj.contains("min_confidence")) {
        min_confidence = json_obj["min_confidence"];
    }
    if (json_obj.contains("min_area")) {
        min_area = json_obj["min_area"];
    }
    if (json_obj.contains("max_area")) {
        max_area = json_obj["max_area"];
    }
    if (json_obj.contains("enable_nms")) {
        enable_nms = json_obj["enable_nms"];
    }
    if (json_obj.contains("nms_threshold")) {
        nms_threshold = json_obj["nms_threshold"];
    }
    if (json_obj.contains("max_aspect_ratio")) {
        max_aspect_ratio = json_obj["max_aspect_ratio"];
    }
    if (json_obj.contains("roundness_min")) {
        roundness_min = json_obj["roundness_min"];
    }
    if (json_obj.contains("roundness_max")) {
        roundness_max = json_obj["roundness_max"];
    }
    if (json_obj.contains("particle_diameter_min")) {
        particle_diameter_min = json_obj["particle_diameter_min"];
    }
    if (json_obj.contains("particle_diameter_max")) {
        particle_diameter_max = json_obj["particle_diameter_max"];
    }
    if (json_obj.contains("gray_dead")) {
        gray_dead = json_obj["gray_dead"];
    }
    if (json_obj.contains("dead_slide")) {
        dead_slide = json_obj["dead_slide"];
    }
    if (json_obj.contains("yeast_size")) {
        yeast_size = json_obj["yeast_size"];
    }
}

nlohmann::json FilterParams::toJson() const {
    nlohmann::json json_obj;
    json_obj["min_confidence"] = min_confidence;
    json_obj["min_area"] = min_area;
    json_obj["max_area"] = max_area;
    json_obj["enable_nms"] = enable_nms;
    json_obj["nms_threshold"] = nms_threshold;
    json_obj["max_aspect_ratio"] = max_aspect_ratio;
    json_obj["roundness_min"] = roundness_min;
    json_obj["roundness_max"] = roundness_max;
    json_obj["particle_diameter_min"] = particle_diameter_min;
    json_obj["particle_diameter_max"] = particle_diameter_max;
    json_obj["gray_dead"] = gray_dead;
    json_obj["dead_slide"] = dead_slide;
    json_obj["yeast_size"] = yeast_size;
    return json_obj;
}

// UnifiedConfig 实现
UnifiedConfig UnifiedConfig::fromFile(const std::string& config_path, int model_index) {
    // 构造新的配置文件路径
    std::string new_config_path = config_path + "/config/" + std::to_string(model_index) + ".json";
    
    std::ifstream file(new_config_path);
    if (!file.is_open()) {
        throw UnifiedException(UnifiedStatus::INVALID_CONFIG, 
                             "Failed to open config file: " + new_config_path);
    }
    
    nlohmann::json json_obj;
    try {
        file >> json_obj;
    } catch (const std::exception& e) {
        throw UnifiedException(UnifiedStatus::INVALID_CONFIG, 
                             "Failed to parse JSON config: " + std::string(e.what()));
    }
    
    return fromJson(json_obj, config_path, model_index);
}

UnifiedConfig UnifiedConfig::fromJson(const nlohmann::json &json_obj, const std::string& config_path, int model_index)
{
    UnifiedConfig config;
    config.model_index = model_index;

    if (json_obj.contains("task_name"))
    {
        config.task_name = json_obj["task_name"];
    }

    if (json_obj.contains("preferred_backend"))
    {
        config.preferred_backend = parseBackendType(json_obj["preferred_backend"]);
    }

    if (json_obj.contains("model_file"))
    {
        // 如果提供了config_path，则使用动态路径
        if (!config_path.empty()) {
            config.model_path = config_path + "/weights/" + json_obj["model_file"].get<std::string>();
        } else {
            config.model_path = json_obj["model_file"];
        }
    }

    if (json_obj.contains("classes"))
    {
        config.classes = json_obj["classes"].get<std::vector<std::string>>();
    }

    if (json_obj.contains("mapSize"))
    {
        config.mapSize = json_obj["mapSize"].get<std::vector<std::vector<int>>>();
    }

    if (json_obj.contains("model_input_size"))
    {
        config.model_input_size = json_obj["model_input_size"].get<std::vector<int>>();
    }

    if (json_obj.contains("conf"))
    {
        config.conf = json_obj["conf"];
    }

    if (json_obj.contains("iou"))
    {
        config.iou = json_obj["iou"];
    }

    if (json_obj.contains("large_object_classes"))
    {
        config.large_object_classes = json_obj["large_object_classes"].get<std::vector<std::string>>();
    }

    if (json_obj.contains("model_task"))
    {
        config.model_task = json_obj["model_task"];
    }

    if (json_obj.contains("model_type"))
    {
        config.model_type = json_obj["model_type"];
    }

    if (json_obj.contains("num_threads"))
    {
        config.num_threads = json_obj["num_threads"];
    }

    if (json_obj.contains("not_plot"))
    {
        config.not_plot = json_obj["not_plot"];
    }

    if (json_obj.contains("input_data_type"))
    {
        config.input_data_type = json_obj["input_data_type"];
    }

    return config;
}

nlohmann::json UnifiedConfig::toJson() const {
    nlohmann::json json_obj;
    
    // 统一配置特有字段
    json_obj["preferred_backend"] = getBackendTypeString(preferred_backend);
    
    // 原始UnifiedConfig字段
    json_obj["task_name"] = task_name;
    json_obj["model_file"] = model_path;
    json_obj["classes"] = classes;
    json_obj["mapSize"] = mapSize;
    json_obj["model_input_size"] = model_input_size;
    json_obj["conf"] = conf;
    json_obj["iou"] = iou;
    json_obj["large_object_classes"] = large_object_classes;
    json_obj["model_task"] = model_task;
    json_obj["model_type"] = model_type;
    json_obj["num_threads"] = num_threads;
    json_obj["not_plot"] = not_plot;
    json_obj["model_index"] = model_index;
    json_obj["input_data_type"] = input_data_type;
    
    return json_obj;
}

void UnifiedConfig::saveToFile(const std::string& config_path) const {
    std::ofstream file(config_path);
    if (!file.is_open()) {
        throw UnifiedException(UnifiedStatus::INVALID_CONFIG, 
                             "Failed to create config file: " + config_path);
    }
    
    try {
        file << toJson().dump(4);
    } catch (const std::exception& e) {
        throw UnifiedException(UnifiedStatus::INVALID_CONFIG, 
                             "Failed to write config file: " + std::string(e.what()));
    }
}

TaskType UnifiedConfig::getTaskType() const {
    std::string task_lower = model_task;
    std::transform(task_lower.begin(), task_lower.end(), task_lower.begin(), ::tolower);
    
    if (task_lower.find("detection") != std::string::npos) {
        return TaskType::DETECT;
    } else if (task_lower.find("segmentation") != std::string::npos) {
        return TaskType::SEGMENT;
    } else if (task_lower.find("classification") != std::string::npos) {
        return TaskType::CLASSIFY;
    }
    
    // 默认返回检测任务
    return TaskType::DETECT;
}


BackendType UnifiedConfig::parseBackendType(const std::string& backend_str) {
    std::string backend_lower = backend_str;
    std::transform(backend_lower.begin(), backend_lower.end(), backend_lower.begin(), ::tolower);
    
    if (backend_lower == "auto") {
        return BackendType::AUTO;
    } else if (backend_lower == "rknn") {
        return BackendType::RKNN;
    } else if (backend_lower == "ascend") {
        return BackendType::ASCEND;
    } else if (backend_lower == "tensorrt") {
        return BackendType::TENSORRT;
    } else {
        throw UnifiedException(UnifiedStatus::INVALID_CONFIG, 
                             "Unknown backend type: " + backend_str);
    }
}

} // namespace edge_infer