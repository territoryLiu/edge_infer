#include "extensions/oversize/oversize_processor.h"
#include <thread>
#include <queue>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <future>
#include <iostream>
#include <fstream>

namespace oversize {

OversizeProcessor::OversizeProcessor(const std::string &config_path, int model_index)
{
    NN_LOG_INFO("Loading config from: %s", (config_path + "/config/" + std::to_string(model_index) + ".json").c_str());
    std::ifstream file(config_path + "/config/" + std::to_string(model_index) + ".json");
    if (!file.is_open()) {
        throw UnifiedException(UnifiedStatus::INVALID_CONFIG, 
                             "Failed to open config file: " + config_path + "/config/" + std::to_string(model_index) + ".json");
    }
    
    nlohmann::json json_obj;
    try {
        file >> json_obj;
    } catch (const std::exception& e) {
        throw UnifiedException(UnifiedStatus::INVALID_CONFIG, 
                             "Failed to parse JSON config: " + std::string(e.what()));
    }
    
    config_ = edge_infer::UnifiedConfig::fromJson(json_obj, config_path, model_index);
    NN_LOG_INFO("Config loaded. model_file: %s, model_task: %s", config_.model_path.c_str(), config_.model_task.c_str());

    // 初始化切片器和合并器
    slicer_ = std::make_unique<oversize::ImageSlicer>(640, 640, 100, 100);
    merger_ = std::make_unique<oversize::ResultMerger>(config_.iou, true, 3, 0);

    auto status = initInferenceEngine();
    if (status != edge_infer::UnifiedStatus::SUCCESS)
    {
        NN_LOG_ERROR("Failed to initInferenceEngine processor");
    }
}

OversizeProcessor::~OversizeProcessor() {
    // 清理推理引擎
    inference_engines_.clear();
}

UnifiedStatus OversizeProcessor::initInferenceEngine() {
    try {
        int num_engines = config_.num_threads > 0 ? config_.num_threads : 1;
        NN_LOG_INFO("Initializing %d inference engines", num_engines);
        
        inference_engines_.clear();
        
        for (int i = 0; i < num_engines; ++i) {
            NN_LOG_INFO("Creating inference engine %d/%d", i+1, num_engines);
            
            auto engine = edge_infer::TaskFactory::createTaskFromConfig(
                config_.getBackendType(), config_);
            
            if (!engine) {
                NN_LOG_ERROR("Failed to create inference engine %d", i);
                // 清理已创建的引擎
                inference_engines_.clear();
                return edge_infer::UnifiedStatus::INITIALIZATION_FAILED;
            }

            inference_engines_.push_back(std::move(engine));
        }

        initialized_ = true;
        NN_LOG_INFO("Successfully initialized %d inference engines", num_engines);
        return edge_infer::UnifiedStatus::SUCCESS;
    } catch (const std::exception& e) {
        NN_LOG_ERROR("Exception during inference engine initialization: %s", e.what());
        // 清理已创建的引擎
        inference_engines_.clear();
        return edge_infer::UnifiedStatus::INITIALIZATION_FAILED;
    }
}

UnifiedStatus OversizeProcessor::process(cv::Mat& image, std::vector<Detection>& detections, 
                                         const FilterParams& filter_params) {
    if (!initialized_) {
        return edge_infer::UnifiedStatus::ENGINE_NOT_INITIALIZED;
    }

    // 检查是否为灰度图像，如果是则转换为彩色图像
    if (image.channels() == 1)
    {
        NN_LOG_INFO("Input image is grayscale, converting to BGR");
        cv::Mat color_img;
        cv::cvtColor(image, color_img, cv::COLOR_GRAY2BGR);
        image = color_img;
    }

    // 初始化任务状态
    production_finished_ = false;
    completed_tasks_ = 0;
    
    // 切割图像并获取切片信息
    NN_LOG_INFO("Preparing to slice image with producer-consumer pattern...");
    auto slice_infos = slicer_->slice(image);
    NN_LOG_INFO("Number of slices: %d", static_cast<int>(slice_infos.size()));
    
    // 初始化结果容器
    slice_results_.clear();
    slice_results_.resize(slice_infos.size());
    total_tasks_ = slice_infos.size();

    // 创建并启动生产者和消费者线程
    std::vector<std::thread> threads;
    
    // 启动生产者线程（传递切片信息而不是原始图像）
    threads.emplace_back([this, slice_infos]() {
        NN_LOG_INFO("Producer thread started");
        
        for (size_t i = 0; i < slice_infos.size(); ++i) {
            // 等待队列有空间
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this] { return task_queue_.size() < MAX_QUEUE_SIZE || production_finished_; });
            
            if (production_finished_) {
                break;
            }
            
            // 添加任务到队列
            task_queue_.push({slice_infos[i], i});
            NN_LOG_DEBUG("Produced task for slice %d", static_cast<int>(i));
            
            // 通知消费者
            lock.unlock();
            queue_cv_.notify_one();
        }
        
        // 标记生产完成
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            production_finished_ = true;
        }
        queue_cv_.notify_all();
        
        NN_LOG_INFO("Producer thread finished");
    });
    
    // 启动消费者线程（推理引擎数量个线程）
    for (size_t i = 0; i < inference_engines_.size(); ++i) {
        threads.emplace_back(&OversizeProcessor::consumerThread, this, i);
    }
    
    // 等待所有线程完成
    for (auto& t : threads) {
        if (t.joinable()) {
            t.join();
        }
    }

    // 合并结果
    NN_LOG_INFO("Merging results from %d slices", static_cast<int>(slice_results_.size()));
    std::unordered_set<std::string> large_object_classes(
        config_.large_object_classes.begin(), config_.large_object_classes.end());
    
    detections = merger_->merge(slice_results_, slice_infos, large_object_classes, config_.classes);

    return edge_infer::UnifiedStatus::SUCCESS;
}



void OversizeProcessor::consumerThread(int consumer_id) {
    NN_LOG_INFO("Consumer thread %d started", consumer_id);
    
    while (true) {
        // 获取任务
        std::unique_lock<std::mutex> lock(queue_mutex_);
        queue_cv_.wait(lock, [this] { return !task_queue_.empty() || production_finished_; });
        
        // 如果队列为空且生产已完成，退出循环
        if (task_queue_.empty() && production_finished_) {
            break;
        }
        
        // 如果队列不为空，取出任务
        if (!task_queue_.empty()) {
            SliceTask task = task_queue_.front();
            task_queue_.pop();
            
            // 通知其他消费者
            lock.unlock();
            queue_cv_.notify_one();
            
            // 执行推理
            std::vector<Detection> results;
            try {
                auto status = inference_engines_[consumer_id]->run(task.slice_info.slice, results);
                NN_LOG_DEBUG("Inference on slice %d with status %d by consumer %d",
                             static_cast<int>(task.slice_index), static_cast<int>(status), consumer_id);
            } catch (const std::exception& e) {
                NN_LOG_ERROR("Exception during inference on slice %d by consumer %d: %s", 
                            static_cast<int>(task.slice_index), consumer_id, e.what());
                results = std::vector<Detection>();
            } catch (...) {
                NN_LOG_ERROR("Unknown exception during inference on slice %d by consumer %d", 
                            static_cast<int>(task.slice_index), consumer_id);
                results = std::vector<Detection>();
            }

            {
                std::lock_guard<std::mutex> result_lock(queue_mutex_);
                if (task.slice_index < slice_results_.size()) {
                    slice_results_[task.slice_index] = std::move(results);
                }
                completed_tasks_++;
                
                // 通知等待完成的线程
                if (completed_tasks_ >= total_tasks_) {
                    completion_cv_.notify_all();
                }
            }
        }
    }
    
    NN_LOG_INFO("Consumer thread %d finished", consumer_id);
}

void OversizeProcessor::waitForCompletion() {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    completion_cv_.wait(lock, [this] { return completed_tasks_ >= total_tasks_; });
}

UnifiedStatus OversizeProcessor::visualize(cv::Mat& image, const std::vector<Detection>& detections, 
                                           bool draw_slices) {
    // 遍历 objects 绘制轮廓和边界框
    for (const auto &detection : detections)
    {
        // 绘制边界框
        // cv::rectangle(image, detection.box, detection.color, 1); // 边框宽度为 2
        // std::string label = detection.className;
        std::string label = detection.className + ": " + std::to_string(static_cast<int>(detection.confidence * 100)) + "%";
        // std::string label = std::to_string(static_cast<int>(detection.confidence * 100)) + "%";
        cv::putText(image, label, cv::Point(detection.box.x, detection.box.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, detection.color, 1);

        if (!detection.segmentationPoints.empty())
        {
            // // 创建一个与 img 相同的空白图像用于颜色覆盖
            // cv::Mat overlay = cv::Mat::zeros(image.size(), image.type());

            // std::vector<std::vector<cv::Point>> fillPoly = {detection.segmentationPoints};
            // cv::fillPoly(overlay, fillPoly, detection.segment_color);

            // // 添加半透明覆盖效果
            // cv::addWeighted(overlay, 0.3, image, 1.0, 0, image); // 0.5 是覆盖的透明度

            // // 绘制分割轮廓
            cv::polylines(image, detection.segmentationPoints, true, detection.segment_color, 1);

            // // 计算文本显示位置
            // cv::Point text_org(detection.box.x, detection.box.y + detection.box.height + 15);

            // // 显示面积
            // std::string area_label = "Area: " + std::to_string(int(detection.contour_area));
            // cv::putText(image, area_label, text_org, cv::FONT_HERSHEY_SIMPLEX, 0.5, detection.color, 1);
            // text_org.y += 15; // 换行

            // // 显示圆度
            // std::string roundness_label = "Roundness: " + std::to_string(detection.roundness);
            // cv::putText(image, roundness_label, text_org, cv::FONT_HERSHEY_SIMPLEX, 0.5, detection.color, 1);
            // text_org.y += 15; // 换行

            // // 显示粒径
            // std::string diameter_label = "Diameter: " + std::to_string(detection.particle_diameter);
            // cv::putText(image, diameter_label, text_org, cv::FONT_HERSHEY_SIMPLEX, 0.5, detection.color, 1);
            // text_org.y += 15; // 换行

            // // 显示平均灰度值
            // std::string gray_label = "Gray: " + std::to_string(detection.gray_value);
            // cv::putText(image, gray_label, text_org, cv::FONT_HERSHEY_SIMPLEX, 0.5, detection.color, 1);

            // 依据质心画外径
            // cv::circle(image, detection.center, detection.particle_diameter_in / 3.0, cv::Scalar{0, 0, 255}, 1); // 画质心
                }
    }


    return edge_infer::UnifiedStatus::SUCCESS;
}

} // namespace oversize