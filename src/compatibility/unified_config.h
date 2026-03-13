/**
 * @file unified_config.h
 * @brief 统一动态库配置结构定义
 * @author AI Assistant
 * @date 2025
 */

#ifndef UNIFIED_CONFIG_H
#define UNIFIED_CONFIG_H

#include <string>
#include <vector>
#include "compatibility/unified_status.h"
#include "inference/task_type.h"
#include "json.hpp"


namespace edge_infer {

/**
 * @brief 过滤参数结构
 * 
 * 用于大尺寸图像处理的过滤参数
 */
struct FilterParams {
    float min_confidence = 0.5f;           ///< 最小置信度阈值
    float min_area = 0.0f;                  ///< 最小区域面积
    float max_area = 10000.0f;              ///< 最大区域面积
    bool enable_nms = true;                 ///< 是否启用非极大值抑制
    float nms_threshold = 0.4f;             ///< NMS阈值
    float max_aspect_ratio = 1000.0f;       ///< 最大长宽比
    float roundness_min = 0.0f;             ///< 最小圆度
    float roundness_max = 1.0f;             ///< 最大圆度
    float particle_diameter_min = 0.0f;     ///< 最小粒径
    float particle_diameter_max = 100.0f;   ///< 最大粒径
    float gray_dead = 0.0f;                 ///< 灰度死亡阈值
    float dead_slide = 0.0f;                ///< 死亡滑动阈值
    float yeast_size = 3.0f;                ///< 酵母大小比例
    
    /**
     * @brief 默认构造函数
     */
    FilterParams() = default;
    
    /**
     * @brief 从JSON对象构造
     * @param json_obj JSON对象
     */
    explicit FilterParams(const nlohmann::json& json_obj);
    
    /**
     * @brief 转换为JSON对象
     * @return JSON对象
     */
    nlohmann::json toJson() const;
};

/**
 * @brief 统一配置结构
 * 
 * 包含统一动态库的所有配置参数
 */
struct UnifiedConfig {
    BackendType preferred_backend = BackendType::AUTO;  ///< 首选后端类型
    std::string model_path;                             ///< 模型文件路径
    int model_index = 0;                                ///< 模型索引
    
    // 从原始UnifiedConfig继承的配置
    std::string task_name;                              ///< 任务名称
    std::vector<std::string> classes;                   ///< 类别列表
    std::vector<std::vector<int>> mapSize;              ///< FPN层映射尺寸
    std::vector<int> model_input_size;                  ///< 
    float conf = 0.5f;                                  ///< 置信度阈值
    float iou = 0.4f;                                   ///< IOU阈值
    std::vector<std::string> large_object_classes;      ///< 大目标类别
    std::string model_task;                             ///< 模型任务类型
    std::string model_type;                             ///< 模型类型（如 yolov8, rtdetr 等）
    int num_threads = 1;                                ///< 线程数
    bool not_plot = false;                              ///< 不绘制结果
    std::string input_data_type = "uint8";              ///< 输入数据类型 (uint8 或 float)
    
    /**
     * @brief 默认构造函数
     */
    UnifiedConfig() = default;
    
    /**
     * @brief 从JSON文件加载配置
     * @param config_path 配置文件路径
     * @param model_index 模型索引
     * @return 统一配置对象
     * @throws UnifiedException 配置加载失败时抛出异常
     */
    static UnifiedConfig fromFile(const std::string& config_path, int model_index = 0);
    
    /**
     * @brief 从JSON对象加载配置
     * @param json_obj JSON对象
     * @param config_path 配置根路径
     * @param model_index 模型索引
     * @return 统一配置对象
     * @throws UnifiedException 配置解析失败时抛出异常
     */
    static UnifiedConfig fromJson(const nlohmann::json& json_obj, const std::string& config_path = "", int model_index = 0);
    
    /**
     * @brief 转换为JSON对象
     * @return JSON对象
     */
    nlohmann::json toJson() const;
    
    /**
     * @brief 保存配置到文件
     * @param config_path 配置文件路径
     * @throws UnifiedException 保存失败时抛出异常
     */
    void saveToFile(const std::string& config_path) const;
    
    /**
     * @brief 获取任务类型
     * @return 任务类型枚举
     */
    TaskType getTaskType() const;
    
    /**
     * @brief 获取后端类型
     * @return 后端类型
     */
    BackendType getBackendType() const { return preferred_backend; }

private:
    /**
     * @brief 从JSON对象解析基础配置
     * @param json_obj JSON对象
     */
    void parseFromJson(const nlohmann::json& json_obj);
    
    /**
     * @brief 解析后端类型字符串
     * @param backend_str 后端类型字符串
     * @return 后端类型枚举
     */
    static BackendType parseBackendType(const std::string& backend_str);
};

} // namespace edge_infer

#endif // UNIFIED_CONFIG_H