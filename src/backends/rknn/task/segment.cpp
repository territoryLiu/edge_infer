#include "backends/rknn/task/segment.h"
#include <algorithm>
#include <cmath>
#include "compatibility/cv_draw.hpp"

// Sigmoid function
inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// IOU calculation function
inline float IOU(float xmin1, float ymin1, float xmax1, float ymax1,
                 float xmin2, float ymin2, float xmax2, float ymax2) {
    float w = std::max(0.0f, std::min(xmax1, xmax2) - std::max(xmin1, xmin2));
    float h = std::max(0.0f, std::min(ymax1, ymax2) - std::max(ymin1, ymin2));
    float intersection = w * h;
    float area1 = (xmax1 - xmin1) * (ymax1 - ymin1);
    float area2 = (xmax2 - xmin2) * (ymax2 - ymin2);
    return intersection / (area1 + area2 - intersection);
}

// 新的构造函数（推荐使用）- 支持依赖注入
RKNNSegmentInfer::RKNNSegmentInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine)
    : RknnBase(config, engine)
{
    mask_seg_w_ = config.model_input_size[1] / 4;
    mask_seg_h_ = config.model_input_size[0] / 4;
    NN_LOG_INFO("RKNNSegmentInfer initialized with dependency injection");
}

bool RKNNSegmentInfer::GetSegmentResult(float **pBlob, std::vector<Detection> &objects)
{
    int maskNum = 32;
    int gridIndex = -2;
    std::vector<SegmentRect> detectRects;

    for (int index = 0; index < headNum; index++)
    {
        float *reg = (float *)pBlob[index * 2 + 0];
        float *cls = (float *)pBlob[index * 2 + 1];
        float *msk = (float *)pBlob[index + headNum * 2];

        int h_size = mapSize[index][0];
        int w_size = mapSize[index][1];
        int hw = h_size * w_size;

        for (int h = 0; h < h_size; h++)
        {
            for (int w = 0; w < w_size; w++)
            {
                gridIndex += 2;

                float cls_max = cls[h * w_size + w];
                int cls_index = 0;

                for (int cl = 1; cl < class_num_; cl++)
                {
                    float cls_val = cls[cl * hw + h * w_size + w];
                    if (cls_val > cls_max)
                    {
                        cls_max = cls_val;
                        cls_index = cl;
                    }
                }

                cls_max = fmaxf(fminf(cls_max, 40.0f), -40.0f);
                cls_max = sigmoid(cls_max);

                if (cls_max > confThreshold_)
                {
                    float cx = meshgrid[gridIndex + 0];
                    float cy = meshgrid[gridIndex + 1];

                    float l = reg[0 * hw + h * w_size + w];
                    float t = reg[1 * hw + h * w_size + w];
                    float r = reg[2 * hw + h * w_size + w];
                    float b = reg[3 * hw + h * w_size + w];

                    float xmin = (cx - l) * strides[index];
                    float ymin = (cy - t) * strides[index];
                    float xmax = (cx + r) * strides[index];
                    float ymax = (cy + b) * strides[index];

                    xmin = fmaxf(xmin, 0.0f);
                    ymin = fmaxf(ymin, 0.0f);
                    xmax = fminf(xmax, static_cast<float>(modelW_));
                    ymax = fminf(ymax, static_cast<float>(modelH_));

                    if (xmin < xmax && ymin < ymax)
                    {
                        SegmentRect temp;
                        temp.xmin = xmin / modelW_;
                        temp.ymin = ymin / modelH_;
                        temp.xmax = xmax / modelW_;
                        temp.ymax = ymax / modelH_;
                        temp.classId = cls_index;
                        temp.score = cls_max;

                        for (int ms = 0; ms < maskNum; ms++)
                        {
                            temp.mask[ms] = msk[ms * hw + h * w_size + w];
                        }

                        detectRects.push_back(temp);
                    }
                }
            }
        }
    }

    std::sort(detectRects.begin(), detectRects.end(),
              [](const SegmentRect &a, const SegmentRect &b)
              { return a.score > b.score; });

    NN_LOG_DEBUG("Segment NMS Before num: %ld", detectRects.size());

    objects.clear();
    float *seg_prototype_data = (float *)pBlob[9];

    for (size_t i = 0; i < detectRects.size(); ++i)
    {
        if (detectRects[i].classId == -1)
            continue;

        const auto &box = detectRects[i];

        for (size_t j = i + 1; j < detectRects.size(); ++j)
        {
            if (detectRects[j].classId == -1)
                continue;

            const auto &box2 = detectRects[j];
            float iou = IOU(box.xmin, box.ymin, box.xmax, box.ymax,
                            box2.xmin, box2.ymin, box2.xmax, box2.ymax);
            if (iou > iouThreshold_)
            {
                detectRects[j].classId = -1;
            }
        }

        Detection det;
        det.class_id = box.classId;
        det.confidence = box.score;
        det.box = cv::Rect(
            cv::saturate_cast<int>(box.xmin * modelW_ + 0.5f),
            cv::saturate_cast<int>(box.ymin * modelH_ + 0.5f),
            cv::saturate_cast<int>((box.xmax - box.xmin) * modelW_ + 0.5f),
            cv::saturate_cast<int>((box.ymax - box.ymin) * modelH_ + 0.5f));
        det.color = colorPalette[det.class_id];
        det.className = model_config_.classes[det.class_id];

        int left = cv::saturate_cast<int>(box.xmin * mask_seg_w_ + 0.5f);
        int top = cv::saturate_cast<int>(box.ymin * mask_seg_h_ + 0.5f);
        int right = cv::saturate_cast<int>(box.xmax * mask_seg_w_ + 0.5f);
        int bottom = cv::saturate_cast<int>(box.ymax * mask_seg_h_ + 0.5f);

        left = std::max(0, left);
        top = std::max(0, top);
        right = std::min(mask_seg_w_, right);
        bottom = std::min(mask_seg_h_, bottom);

        if (left < right && top < bottom)
        {
            cv::Mat single_mask_proto = cv::Mat::zeros(mask_seg_h_, mask_seg_w_, CV_32FC1);

            for (int h = top; h < bottom; ++h)
            {
                for (int w = left; w < right; ++w)
                {
                    float sum = 0.0f;
                    for (int s = 0; s < maskNum; ++s)
                    {
                        sum += box.mask[s] *
                               seg_prototype_data[s * mask_seg_h_ * mask_seg_w_ + h * mask_seg_w_ + w];
                    }
                    single_mask_proto.at<float>(h, w) = 1.0f / (1.0f + std::exp(-sum));
                }
            }

            cv::Mat single_mask_resized;
            cv::resize(single_mask_proto, single_mask_resized, cv::Size(modelW_, modelH_),
                       0, 0, cv::INTER_LINEAR);

            cv::Mat mask_8u;
            single_mask_resized.convertTo(mask_8u, CV_8U, 255.0);
            cv::Mat binary_mask;
            cv::threshold(mask_8u, binary_mask, 127, 255, cv::THRESH_BINARY);

            std::vector<std::vector<cv::Point>> contours;
            std::vector<cv::Vec4i> hierarchy;
            cv::findContours(binary_mask, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

            if (!contours.empty())
            {
                auto largest_contour_it = std::max_element(
                    contours.begin(), contours.end(),
                    [](const std::vector<cv::Point> &a, const std::vector<cv::Point> &b)
                    {
                        return cv::contourArea(a) < cv::contourArea(b);
                    });

                if (largest_contour_it != contours.end())
                {
                    det.segmentationPoints = *largest_contour_it;
                }
            }
            else
            {
                NN_LOG_INFO("No contours found for detection %zu", i);
            }
        }
        else
        {
            NN_LOG_INFO("Invalid bbox for segmentation [%d, %d, %d, %d] on mask [%d, %d]", left, top, right, bottom, mask_seg_w_, mask_seg_h_);
        }

        objects.push_back(det);
    }

    NN_LOG_DEBUG("Segment Final results count: %ld", objects.size());
    return true;
}

bool RKNNSegmentInfer::postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects)
{
    void *output_data[10];  // 分割模型通常有10个输出

    for (int i = 0; i < output_tensors_.size(); i++)
    {
        output_data[i] = (void *)output_tensors_[i].data;
    }
    
    GetSegmentResult((float **)output_data, objects);

    return true;
}
