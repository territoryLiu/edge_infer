#include <filesystem>
#include <iostream>
#include <string>
#include <numeric>
#include "extensions/oversize/oversize_processor.h"
#include "compatibility/unified_config.h"
#include "compatibility/cv_draw.hpp"

namespace fs = std::filesystem;

int main(int argc, char **argv) {
    // 设置输入输出路径
    std::string img_folder = "/root/workspace/edge_deploy/workspace/21";
    fs::path image_folder_path(img_folder);
    std::string output_img_folder = image_folder_path.string() + "_oversize_analysis";
    fs::create_directories(output_img_folder);
    
    // 设置过滤参数
    edge_infer::FilterParams params;
    params.min_area = 0.0;
    params.yeast_size = 3.0;
    
    // 创建大尺寸图像处理器
    int model_index = 21;
    std::string config_path = "/root/workspace/edge_deploy/models";
    oversize::OversizeProcessor processor(config_path, model_index);

    // 处理文件夹中的所有图像
    for (const auto &entry : fs::recursive_directory_iterator(img_folder)) {
        if (entry.is_regular_file()) {
            std::string image_filename = entry.path().string();
            NN_LOG_INFO("Processing image: %s", image_filename.c_str());

            // 读取图像
            cv::Mat img = cv::imread(image_filename, cv::IMREAD_UNCHANGED);
            
            // 处理图像
            std::vector<Detection> objects;
            auto status = processor.process(img, objects, params);
            if (status != edge_infer::UnifiedStatus::SUCCESS) {
                NN_LOG_ERROR("Failed to process image: %s", image_filename.c_str());
                continue;
            }
            
            processor.visualize(img, objects);
            // 保存结果图像
            std::string output_img_path = output_img_folder + "/" + 
                entry.path().filename().replace_extension(".jpg").string();
            cv::imwrite(output_img_path, img);

            // // 生成 JSON 文件的路径
            // std::string json_path = output_img_folder + "/" + entry.path().filename().replace_extension(".json").string();
            // fs::path dir_path = fs::path(json_path).parent_path();
            // SaveDetectionAsLabelMeJson(json_path, objects, img, image_filename);
            // NN_LOG_INFO("save json in: %s", json_path.c_str());

            // std::string image_filename_fold = entry.path().filename().stem().string();
            // std::string crop_output_folder = output_img_folder + "/" + image_filename_fold;
            // std::filesystem::create_directories(crop_output_folder);
            // CropAndSaveObjectsByClass(objects, img, image_filename, crop_output_folder);
        }
    }
    
    return 0;
}
