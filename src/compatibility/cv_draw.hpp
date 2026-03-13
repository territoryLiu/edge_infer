#pragma once

#include <opencv2/opencv.hpp>
#include "logging.hpp" 
#include "json.hpp" 
#include <fstream>
#include <iomanip> // std::setw
#include <numeric> // std::accumulate
#include <unordered_map>
#include <filesystem>
#include <cmath>

namespace fs = std::filesystem;
using json = nlohmann::json;

// =======================
// 全局颜色调色板（inline 避免 ODR）
// =======================
inline std::vector<cv::Scalar> colorPalette = {
    cv::Scalar(0, 0, 255),     // 红色
    cv::Scalar(255, 0, 0),     // 蓝色
    cv::Scalar(0, 255, 255),   // 黄色
    cv::Scalar(0, 255, 0),     // 绿色
    cv::Scalar(255, 0, 255),   // 紫色
    cv::Scalar(255, 255, 0),   // 青色
    cv::Scalar(128, 0, 0),     // 深红
    cv::Scalar(0, 128, 0),     // 深绿
    cv::Scalar(0, 0, 128),     // 深蓝
    cv::Scalar(128, 128, 128), // 灰色
    cv::Scalar(192, 192, 192), // 浅灰
    cv::Scalar(255, 255, 255), // 白色
    cv::Scalar(0, 0, 0)        // 黑色
};

/**
 * @brief 在图像上绘制检测结果（边界框、分割、标签）
 */
inline void DrawResults(cv::Mat &img, const std::vector<Detection> &objects)
{
    NN_LOG_DEBUG("draw %ld objects", objects.size());

    for (const auto &detection : objects)
    {
        cv::rectangle(img, detection.box, detection.color, 1);

        cv::Mat overlay = cv::Mat::zeros(img.size(), img.type());
        if (!detection.segmentationPoints.empty())
        {
            std::vector<std::vector<cv::Point>> fillPoly = {detection.segmentationPoints};
            cv::fillPoly(overlay, fillPoly, detection.segment_color);
        }

        cv::addWeighted(overlay, 0.5, img, 1.0, 0, img);

        if (!detection.segmentationPoints.empty())
        {
            cv::polylines(img, detection.segmentationPoints, true, detection.segment_color, 1);
        }

        std::string label = detection.className + ": " +
                            std::to_string(static_cast<int>(detection.confidence * 100)) + "%";
        cv::putText(img, label, cv::Point(detection.box.x, detection.box.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, detection.color, 1);
    }
}


/**
 * @brief 保存检测结果为 LabelMe JSON 格式
 */
inline void SaveDetectionAsLabelMeJson(const std::string &json_path,
                                       const std::vector<Detection> &objects,
                                       const cv::Mat &img,
                                       const std::string &img_path)
{
    json labelme_json;
    labelme_json["version"] = "4.5.9";
    labelme_json["flags"] = json::object();
    labelme_json["shapes"] = json::array();
    labelme_json["imagePath"] = fs::path(img_path).filename().string();
    labelme_json["imageHeight"] = img.rows;
    labelme_json["imageWidth"] = img.cols;
    labelme_json["imageData"] = nullptr;

    for (const auto &obj : objects)
    {
        json shape;
        shape["label"] = obj.className;
        shape["group_id"] = nullptr;
        shape["flags"] = json::object();
        shape["score"] = obj.confidence;

        if (!obj.segmentationPoints.empty())
        {
            shape["shape_type"] = "polygon";
            json points_array = json::array();
            for (const auto &pt : obj.segmentationPoints)
            {
                points_array.push_back({pt.x, pt.y});
            }
            shape["points"] = points_array;
        }
        else
        {
            shape["shape_type"] = "rectangle";
            shape["points"] = {
                {obj.box.x, obj.box.y},
                {obj.box.x + obj.box.width, obj.box.y + obj.box.height}};
        }
        labelme_json["shapes"].push_back(shape);
    }

    std::ofstream json_file(json_path);
    if (json_file.is_open())
    {
        json_file << std::setw(4) << labelme_json << std::endl;
        json_file.close();
    }
    else
    {
        std::cerr << "Failed to open file: " << json_path << std::endl;
    }
}


/**
 * @brief 按类别裁剪并保存目标图像
 */
inline void CropAndSaveObjectsByClass(const std::vector<Detection> &objects,
                                      const cv::Mat &img,
                                      const std::string &image_filename,
                                      const std::string &output_folder)
{
    std::unordered_map<std::string, int> class_count;

    for (const auto &obj : objects)
    {
        class_count[obj.className]++;
        std::string class_folder = output_folder + "/" + obj.className;
        fs::create_directories(class_folder);

        cv::Mat cropped_img;
        if (!obj.segmentationPoints.empty())
        {
            cv::Rect bounding_rect = cv::boundingRect(obj.segmentationPoints);
            cropped_img = img(bounding_rect).clone();
        }
        else
        {
            cropped_img = img(obj.box).clone();
        }

        fs::path image_path(image_filename);
        std::string cropped_image_name = std::to_string(obj.confidence) + "_" +
                                         image_path.stem().string() + "_" +
                                         obj.className + "_" +
                                         std::to_string(class_count[obj.className]) + ".jpg";
        std::string cropped_image_path = class_folder + "/" + cropped_image_name;

        cv::imwrite(cropped_image_path, cropped_img);
        // NN_LOG_INFO("Saved cropped image: %s", cropped_image_path.c_str());
    }
}

/**
 * @brief 初始化 CSV 文件头（包含类别列）
 */
inline void initialize_csv(const std::vector<std::string> &classes, const std::string &csv_filename)
{
    std::ofstream csv_file(csv_filename);
    if (csv_file.is_open())
    {
        csv_file << "Filename";
        for (const auto &cls : classes)
        {
            csv_file << "," << cls;
        }
        csv_file << "\n";
        csv_file.close();
    }
}

/**
 * @brief 将单张图像的统计结果写入 CSV
 */
inline void write_to_csv(const std::string &filepath,
                         const std::vector<double> &class_counts,
                         const std::string &csv_filename)
{
    fs::path path(filepath);
    std::string filename = path.filename().string();

    std::ofstream csv_file(csv_filename, std::ios::app);
    if (csv_file.is_open())
    {
        csv_file << filename;
        for (const auto &count : class_counts)
        {
            csv_file << "," << count;
        }
        csv_file << "\n";
        csv_file.close();
    }
}