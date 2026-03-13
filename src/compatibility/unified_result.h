/**
 * @file unified_result.h
 * @brief 推理结果封装类定义
 * @author AI Assistant
 * @date 2024
 */

#ifndef INFER_RESULT_H
#define INFER_RESULT_H

#include <vector>
#include <string>
#include <opencv2/opencv.hpp>

struct Detection
{
    // 基础信息
    int class_id{0};         // 类别ID
    std::string className{}; // 类别名称
    float confidence{0.0};   // 置信度
    cv::Scalar color{};      // 显示颜色

    // 检测相关 (目标检测)
    cv::Rect box{};            // 边界框 [x, y, width, height]
    float box_confidence{0.0}; // 边界框置信度

    // 分割相关 (实例分割)
    std::vector<cv::Point> segmentationPoints; // 分割轮廓点
    cv::Mat mask;                              // 分割掩码 (可选)
    cv::Scalar segment_color{};                // 分割颜色
    float mask_confidence{0.0};                // 分割置信度
    bool edge_oversize{false};                 // 边缘大目标标记
    float contour_area{0.0};                   // 轮廓面积
    cv::Point2f center{0, 0};                  // 轮廓质心

    // 关键点相关 (关键点检测)
    std::vector<cv::Point2f> keypoints;      // 关键点坐标
    std::vector<float> keypoints_scores;     // 关键点置信度
    std::vector<std::string> keypoint_names; // 关键点名称

    // 形状特征 (通用几何特征)
    float roundness{0.0};    // 圆度
    float gray_value{0.0};   // 灰度值
    std::vector<int> offset; // 偏移量

    // 尺寸测量 (特定应用特征)
    float particle_diameter{0.0};     // 粒径
    float particle_diameter_out{0.0}; // 外切圆粒径
    float particle_diameter_in{0.0};  // 内切圆粒径
    float long_axis{0.0};             // 长轴
    float short_axis{0.0};            // 短轴

    // 分类特征
    std::vector<float> class_scores; // 所有类别的分数 (分类任务)
    std::string subclass_name{};     // 子类别名称

    // 特定应用特征
    bool sprout{false}; // 是否出芽 (酵母检测)

    // 清空所有数据
    void Clear()
    {
        class_id = 0;
        className.clear();
        confidence = 0.0;
        box = cv::Rect();
        segmentationPoints.clear();
        mask = cv::Mat();
        keypoints.clear();
        keypoints_scores.clear();
        keypoint_names.clear();
        class_scores.clear();
        offset.clear();
        subclass_name.clear();
        color = cv::Scalar();
        segment_color = cv::Scalar();
        edge_oversize = false;
        contour_area = 0.0;
        roundness = 0.0;
        gray_value = 0.0;
        particle_diameter = 0.0;
        particle_diameter_out = 0.0;
        particle_diameter_in = 0.0;
        long_axis = 0.0;
        short_axis = 0.0;
        sprout = false;
        center = cv::Point2f(0, 0);
        box_confidence = 0.0;
        mask_confidence = 0.0;
    }
};

#endif // INFER_RESULT_H
