/**
 * @file oversize_processor.h
 * @brief 大尺寸图像处理器 - 统一架构版本
 * @author AI Assistant
 * @date 2025
 */

#ifndef OVERSIZE_PROCESSOR_H
#define OVERSIZE_PROCESSOR_H

#include <memory>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <mutex>
#include <condition_variable>
#include <future>

#include "compatibility/unified_status.h"
#include "compatibility/unified_config.h"
#include "compatibility/unified_result.h"
#include "inference/task_factory.h"
#include "extensions/oversize/image_slicer.h"
#include "extensions/oversize/result_merger.h"


namespace oversize {
/**
 * @brief 大尺寸图像处理器
 * 
 * 集成到统一架构中的大尺寸图像处理器，使用统一的配置管理、
 * 状态码和异常处理系统
 */
class OversizeProcessor {
public:
    /**
     * @brief 构造函数
     * @param config_path 配置路径
     * @param model_index 模型索引
     */
    OversizeProcessor(const std::string &config_path, int model_index);

    /**
     * @brief 析构函数
     */
    ~OversizeProcessor();
    
    /**
     * @brief 初始化处理器
     * @return 初始化状态
     */
    UnifiedStatus initialize();
    
    /**
     * @brief 处理大尺寸图像（带自定义过滤参数）
     * @param image 输入图像
     * @param detections 输出检测结果
     * @param filter_params 自定义过滤参数
     * @return 处理状态
     */
    UnifiedStatus process(cv::Mat& image, std::vector<Detection>& detections, 
                  const FilterParams& filter_params);

    /**
     * @brief 可视化结果
     * @param image 输入图像
     * @param detections 检测结果
     * @param draw_slices 是否绘制切片边界
     * @return 可视化状态
     */
    UnifiedStatus visualize(cv::Mat& image, const std::vector<Detection>& detections, 
                    bool draw_slices = false);
    
    /**
     * @brief 检查是否已初始化
     * @return true表示已初始化，false表示未初始化
     */
    bool isInitialized() const { return initialized_; }
    
    /**
     * @brief 获取后端类型
     * @return 后端类型
     */
    BackendType getBackendType() const { return config_.getBackendType(); }

private:
    /**
     * @brief 初始化推理引擎
     * @return 初始化状态
     */
    UnifiedStatus initInferenceEngine();

    /**
     * @brief 消费者函数 - 推理线程
     * @param consumer_id 消费者ID
     */
    void consumerThread(int consumer_id);
    
    /**
     * @brief 等待所有推理完成
     */
    void waitForCompletion();

private:
    UnifiedConfig config_;                          ///< 统一配置对象
    bool initialized_{false};                       ///< 初始化状态
    
    std::unique_ptr<oversize::ImageSlicer> slicer_;           ///< 图像切割器
    std::unique_ptr<oversize::ResultMerger> merger_;          ///< 结果合并器

    // 推理引擎相关
    std::vector<std::unique_ptr<InferBase>> inference_engines_; ///< 推理引擎池
    std::mutex engine_mutex_;                       ///< 引擎互斥锁
    std::condition_variable engine_cv_;             ///< 引擎条件变量
    
    // 生产者-消费者模式相关
    struct SliceTask {
        oversize::SliceInfo slice_info;
        size_t slice_index;
    };
    
    std::queue<SliceTask> task_queue_;              ///< 任务队列
    std::vector<std::vector<Detection>> slice_results_; ///< 各切片的推理结果
    std::mutex queue_mutex_;                        ///< 队列互斥锁
    std::condition_variable queue_cv_;              ///< 队列条件变量
    std::condition_variable completion_cv_;         ///< 完成条件变量
    std::atomic<bool> production_finished_{false};  ///< 生产是否完成
    std::atomic<size_t> completed_tasks_{0};        ///< 已完成任务数
    std::atomic<size_t> total_tasks_{0};            ///< 总任务数
    static constexpr int MAX_QUEUE_SIZE = 20;       ///< 最大队列大小
    
};

} // namespace oversize

#endif 