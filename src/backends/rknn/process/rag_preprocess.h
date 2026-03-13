#ifndef RAG_PREPROCESS_H
#define RAG_PREPROCESS_H

#ifdef ENABLE_RGA
#include "utils/logging.hpp"
#include "im2d.h"
#include "rga.h"
#include <opencv2/opencv.hpp>

struct LetterBoxInfo
{
    bool hor;
    float pad;
};

LetterBoxInfo letterbox_rga(const cv::Mat &img, cv::Mat &img_letterbox, float wh_ratio);
void cvimg2tensor_rga(const cv::Mat &img, uint32_t width, uint32_t height, tensor_data_s &tensor);

#endif // ENABLE_RGA

#endif // RAG_PREPROCESS_H