#include "backends/rknn/task/detect.h"
#include <algorithm>
#include <cmath>
#include "compatibility/cv_draw.hpp"

#include <fstream>
#include <iostream>
#include <sstream>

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

RKNNDetectInfer::RKNNDetectInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine)
    : RknnBase(config, engine)
{
    NN_LOG_INFO("RKNNDetectInfer initialized with dependency injection");
}

bool RKNNDetectInfer::GetDetectionResult(float **pBlob, std::vector<Detection> &objects)
{
    int gridIndex = -2;

    std::vector<DetectRect> detectRects;

    for (int index = 0; index < headNum; index++)
    {
        float *reg = (float *)pBlob[index * 2 + 0];
        float *cls = (float *)pBlob[index * 2 + 1];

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
                        DetectRect temp;
                        temp.xmin = xmin / modelW_;
                        temp.ymin = ymin / modelH_;
                        temp.xmax = xmax / modelW_;
                        temp.ymax = ymax / modelH_;
                        temp.classId = cls_index;
                        temp.score = cls_max;
                        detectRects.push_back(temp);
                    }
                }
            }
        }
    }

    // NMS 处理
    std::sort(detectRects.begin(), detectRects.end(),
              [](const DetectRect &a, const DetectRect &b)
              { return a.score > b.score; });

    NN_LOG_DEBUG("NMS Before num: %ld", detectRects.size());
    objects.clear();

    for (size_t i = 0; i < detectRects.size(); ++i)
    {
        if (detectRects[i].classId == -1)
            continue;

        const auto &box1 = detectRects[i];

        Detection det;
        det.class_id = box1.classId;
        det.confidence = box1.score;
        det.box = cv::Rect(
            int(box1.xmin * origin_w + 0.5f),
            int(box1.ymin * origin_h + 0.5f),
            int((box1.xmax - box1.xmin) * origin_w + 0.5f),
            int((box1.ymax - box1.ymin) * origin_h + 0.5f));
        det.color = colorPalette[det.class_id];
        det.className = model_config_.classes[det.class_id];

        objects.push_back(det);

        for (size_t j = i + 1; j < detectRects.size(); ++j)
        {
            if (detectRects[j].classId == -1)
                continue;

            const auto &box2 = detectRects[j];
            float iou = IOU(box1.xmin, box1.ymin, box1.xmax, box1.ymax,
                            box2.xmin, box2.ymin, box2.xmax, box2.ymax);
            if (iou > iouThreshold_)
            {
                detectRects[j].classId = -1;
            }
        }
    }

    return true;
}

bool RKNNDetectInfer::postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects)
{
    void *output_data[6];  // 检测模型通常有6个输出

    for (int i = 0; i < output_tensors_.size(); i++)
    {
        output_data[i] = (void *)output_tensors_[i].data;
    }

    // 使用检测专用的后处理函数
    auto ret = GetDetectionResult((float **)output_data, objects);
    if (!ret)
    {
        NN_LOG_ERROR("GetDetectionResult failed");
        return false;
    }

    return true;
}
