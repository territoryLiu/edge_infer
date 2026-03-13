/**
 * @file infer_base.cpp
 * @brief 推理基类实现
 * @author AI Assistant
 * @date 2025
 */

#include "inference/infer_base.h"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>

InferBase::InferBase(const edge_infer::UnifiedConfig& config, edge_infer::BackendType backend)
    : initialized_(false)
    , model_config_(config)
    , backend_type_(backend)
    , engine_(nullptr)
    , taskType_(config.getTaskType())
    , model_task_(config.getTaskType())
    , modelW_(config.model_input_size[0])
    , modelH_(config.model_input_size[1])
    , confThreshold_(config.conf)
    , iouThreshold_(config.iou)
    , class_num_(config.classes.size())
    , classNames_(config.classes)
    , mapSize(config.mapSize)
{
    // 初始化均值和标准差
    mean_[0] = mean_[1] = mean_[2] = 0.0f;
    std_[0] = std_[1] = std_[2] = 1.0f;
}

InferBase::~InferBase() 
{
    // 清理资源
}

bool InferBase::preprocess(const cv::Mat &img, cv::Mat &image_letterbox)
{
    if (img.empty()) {
        return false;
    }

    // 计算缩放比例
    float scale = std::min(modelW_ / (float)img.cols, modelH_ / (float)img.rows);
    
    // 计算缩放后的尺寸
    int new_width = (int)(img.cols * scale);
    int new_height = (int)(img.rows * scale);
    
    // 创建缩放后的图像
    cv::Mat resized_img;
    cv::resize(img, resized_img, cv::Size(new_width, new_height));
    
    // 创建letterbox图像
    image_letterbox = cv::Mat::zeros(modelH_, modelW_, CV_8UC3);
    image_letterbox.setTo(cv::Scalar(114, 114, 114)); // 填充颜色

    // 计算填充位置
    int top = (modelH_ - new_height) / 2;
    int left = (modelW_ - new_width) / 2;
    
    // 将缩放后的图像复制到letterbox图像中心
    cv::Rect roi(left, top, new_width, new_height);
    resized_img.copyTo(image_letterbox(roi));
    // RGB转 BGR
    cv::cvtColor(image_letterbox, image_letterbox, cv::COLOR_BGR2RGB);

    // cv::imwrite("/root/workspace/edge_deploy/workspace/letterbox_image.bmp", image_letterbox);

    // 记录letterbox信息用于后续解码
    letterBoxInfo_.hor = (new_width * modelH_) > (new_height * modelW_);
    letterBoxInfo_.pad = letterBoxInfo_.hor ? top : left;
    
    // 直接将处理后的图像数据存储到input_tensor_.data
    if (input_tensor_.data) {
        // 检查输入张量的数据类型
        if (input_tensor_.attr.type == NN_TENSOR_UINT8) {
            // 对于UINT8类型，直接复制图像数据
            size_t image_size = image_letterbox.rows * image_letterbox.cols * image_letterbox.channels();
            memcpy(input_tensor_.data, image_letterbox.data, image_size);
        } else if (input_tensor_.attr.type == NN_TENSOR_FLOAT) {
            // 对于FLOAT类型，将图像数据转换为CHW格式并归一化
            // 获取图像尺寸
            int channels = image_letterbox.channels();
            int height = image_letterbox.rows;
            int width = image_letterbox.cols;
            int image_area = height * width;
            
            // 获取图像数据指针
            unsigned char *pimage = image_letterbox.data;
            
            // 获取输出张量指针
            float *pblob = static_cast<float*>(input_tensor_.data);
            
            // 分别指向R、G、B三个通道的数据
            float *phost_r = pblob + image_area * 0;
            float *phost_g = pblob + image_area * 1;
            float *phost_b = pblob + image_area * 2;
            
            // 使用指针方式实现通道转换和归一化
            for (int i = 0; i < image_area; ++i, pimage += 3) {
                *phost_r++ = pimage[0] / 255.0f; // R通道
                *phost_g++ = pimage[1] / 255.0f; // G通道
                *phost_b++ = pimage[2] / 255.0f; // B通道
            }
        }
    }

    // int height = modelH_;
    // int width = modelW_;
    // int channels = 3;
    // int image_area = height * width;

    // // 假设 input_tensor_.data 是 CHW: [R..., G..., B...]
    // float *data = static_cast<float *>(input_tensor_.data);
    // cv::Mat r_plane = cv::Mat(modelH_, modelW_, CV_32F, data + 0 * image_area);
    // cv::Mat g_plane = cv::Mat(modelH_, modelW_, CV_32F, data + 1 * image_area);
    // cv::Mat b_plane = cv::Mat(modelH_, modelW_, CV_32F, data + 2 * image_area);

    // std::vector<cv::Mat> channelsaa = {r_plane, g_plane, b_plane};
    // cv::Mat recovered_img;
    // cv::merge(channelsaa, recovered_img); // HWC, float [0,1]
    // recovered_img.convertTo(recovered_img, CV_8UC3, 255.0);
    // cv::imwrite("/root/workspace/edge_deploy/workspace/recovered_img.bmp", recovered_img);

    return true;
}

void InferBase::letterbox_decode_unified(std::vector<Detection> &objects, bool hor, int pad)
{
    float shift = 0.0f;
    float ratio = 0.0f;

    if (hor)
    {
        ratio = (float)modelW_ / (float)origin_w;
        shift = (modelH_ - ratio * origin_h) * 0.5f;
    }
    else
    {
        ratio = (float)modelH_ / (float)origin_h;
        shift = (modelW_ - ratio * origin_w) * 0.5f;
    }

    for (auto &obj : objects)
    {
        if (hor)
        {
            obj.box.x = (obj.box.x - pad) / ratio;
            obj.box.width = obj.box.width / ratio;
            obj.box.y = (obj.box.y - shift) / ratio;
            obj.box.height = obj.box.height / ratio;
            
            // 处理分割点坐标
            for (auto &point : obj.segmentationPoints) {
                point.x = (point.x - pad) / ratio;
                point.y = (point.y - shift) / ratio;
                
                // 确保分割点在图像范围内
                point.x = std::max(0.0f, std::min((float)point.x, (float)(origin_w - 1)));
                point.y = std::max(0.0f, std::min((float)point.y, (float)(origin_h - 1)));
            }
        }
        else
        {
            obj.box.x = (obj.box.x - shift) / ratio;
            obj.box.width = obj.box.width / ratio;
            obj.box.y = (obj.box.y - pad) / ratio;
            obj.box.height = obj.box.height / ratio;
            
            // 处理分割点坐标
            for (auto &point : obj.segmentationPoints) {
                point.x = (point.x - shift) / ratio;
                point.y = (point.y - pad) / ratio;
                
                // 确保分割点在图像范围内
                point.x = std::max(0.0f, std::min((float)point.x, (float)(origin_w - 1)));
                point.y = std::max(0.0f, std::min((float)point.y, (float)(origin_h - 1)));
            }
        }

        // 确保边界框在图像范围内
        obj.box.x = std::max(0, std::min(obj.box.x, origin_w));
        obj.box.y = std::max(0, std::min(obj.box.y, origin_h));
        obj.box.width = std::max(0, std::min(obj.box.width, origin_w - obj.box.x));
        obj.box.height = std::max(0, std::min(obj.box.height, origin_h - obj.box.y));
    }
}

bool InferBase::run(const cv::Mat &img, std::vector<Detection> &objects)
{
    if (img.empty()) {
        NN_LOG_ERROR("Input image is empty");
        return false;
    }

    origin_h = img.rows;
    origin_w = img.cols;

    cv::Mat image_letterbox;
    if (!preprocess(img, image_letterbox)) {
        NN_LOG_ERROR("Preprocessing failed");
        return false;
    }

    // 执行推理
    std::vector<tensor_data_s> inputs = {input_tensor_};
    std::vector<tensor_data_s> outputs = output_tensors_; // 使用预先分配的输出张量
    if (engine_) {
        auto ret = engine_->Run(inputs, outputs, true);
        if (ret != edge_infer::UnifiedStatus::SUCCESS) {
            NN_LOG_ERROR("Inference failed with status: %d", static_cast<int>(ret));
            return false;
        }
    } else {
        NN_LOG_ERROR("Inference engine is not initialized");
        return false;
    }

    // 后处理
    if (!postprocess(outputs, objects)) {
        NN_LOG_ERROR("Postprocessing failed");
        return false;
    }

    // 解码letterbox
    letterbox_decode_unified(objects, letterBoxInfo_.hor, letterBoxInfo_.pad);
    
    return true;
}

