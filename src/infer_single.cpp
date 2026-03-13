#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "inference/task_factory.h"
#include "compatibility/unified_config.h"
#include "compatibility/cv_draw.hpp"
#include "inference/infer_base.h"
#include "compatibility/logging.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    // 初始化日志系统
    // init_logging("/root/workspace/edge_deploy/workspace/infer_single.log");
    g_log_level = LOG_LEVEL_INFO;
    NN_LOG_INFO("Starting infer_single application");

    // 加载模型配置
    int model_index = 21;
    std::string base_config_path = "/home/orangepi/workspace/edge_infer/models";

    std::string img_folder = "/home/orangepi/workspace/edge_infer/workspace/21small";
    fs::path image_folder_path(img_folder);
    
    if (!fs::exists(image_folder_path) || !fs::is_directory(image_folder_path)) {
        NN_LOG_ERROR("Image folder does not exist or is not a directory: %s", img_folder.c_str());
        close_logging();
        return 1;
    }

    // 设置输出目录
    std::string output_folder = img_folder + "_output";
    fs::create_directories(output_folder);

    NN_LOG_INFO("Loading configuration from %s with model index %d", base_config_path.c_str(), model_index);
    edge_infer::UnifiedConfig config_;
    config_ = edge_infer::UnifiedConfig::fromFile(base_config_path, model_index);
    NN_LOG_INFO("Configuration loaded successfully. Model path: %s", config_.model_path.c_str());

    // 创建推理任务
    std::unique_ptr<InferBase> engine;
    engine = edge_infer::TaskFactory::createTaskFromConfig(config_.getBackendType(), config_);

    NN_LOG_INFO("*****************************************");
    NN_LOG_INFO("Start processing images");
    for (const auto& entry : fs::directory_iterator(img_folder)) {
        if (entry.is_regular_file() && (entry.path().extension() == ".bmp")) 
        {
            std::string image_filename = entry.path().string();
            
            // 读取图像
            cv::Mat img = cv::imread(image_filename, cv::IMREAD_COLOR);
            if (img.empty()) {
                NN_LOG_WARNING("Failed to read image: %s", image_filename.c_str());
                continue;
            }
            
            // 执行推理
            std::vector<Detection> objects;
            cv::Mat img_copy = img.clone();
            cv::Mat preprocessed_img;
            img_copy.copyTo(preprocessed_img);
            
            bool success = engine->run(preprocessed_img, objects);
        
            DrawResults(img, objects);

            // 保存结果图像
            std::string output_img_path = output_folder + "/" + entry.path().filename().string();
            cv::imwrite(output_img_path, img);
            
            // // 保存JSON结果
            // std::string json_path = output_folder + "/" + entry.path().stem().string() + ".json";
            // SaveDetectionAsLabelMeJson(json_path, objects, preprocessed_img, image_filename);
        } 
        else {
            NN_LOG_DEBUG("Skipping file (not a supported image): %s", entry.path().string().c_str());
        }
    }
    
    NN_LOG_INFO("All images processed successfully");
    NN_LOG_INFO("*****************************************");

    // 显式重置引擎指针以确保正确的析构顺序
    engine.reset();
    
    close_logging();
    return 0;
}