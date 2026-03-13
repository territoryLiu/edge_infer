#include "ascend/task/detect.h"
#include <algorithm>

// 新的构造函数（推荐使用）- 支持依赖注入
AscendDetectInfer::AscendDetectInfer(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine)
    : AscendBase(config, engine)
{
    NN_LOG_INFO("AscendDetectInfer initialized with dependency injection");
}

bool AscendDetectInfer::postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects)
{
    if (outputs.empty() || outputs[0].data == nullptr)
        return false;

    float *outputData = static_cast<float *>(outputs[0].data);
    size_t numBoxes = outputs[0].attr.dims[2]; // 假设 dims[2] 是 anchor 数量
    size_t classNum = classNames_.size();
    const size_t boxAttrs = 4; // cx, cy, w, h

    std::vector<DetectRect> detectRects;

    // Step 1: 按置信度筛选候选框
    for (size_t i = 0; i < numBoxes; ++i)
    {
        float maxScore = 0.0f;
        int maxClassIdx = -1;

        for (size_t j = 0; j < classNum; ++j)
        {
            float score = outputData[(boxAttrs + j) * numBoxes + i];
            if (score > maxScore)
            {
                maxScore = score;
                maxClassIdx = j;
            }
        }

        if (maxScore > confThreshold_)
        {
            float cx = outputData[0 * numBoxes + i];
            float cy = outputData[1 * numBoxes + i];
            float w = outputData[2 * numBoxes + i];
            float h = outputData[3 * numBoxes + i];

            // 转为中心点 → xmin, ymin, xmax, ymax
            float xmin = cx - w / 2.0f;
            float ymin = cy - h / 2.0f;
            float xmax = cx + w / 2.0f;
            float ymax = cy + h / 2.0f;

            DetectRect rect;
            rect.xmin = xmin;
            rect.ymin = ymin;
            rect.xmax = xmax;
            rect.ymax = ymax;
            rect.score = maxScore;
            rect.classId = maxClassIdx;

            detectRects.push_back(rect);
        }
    }

    // Step 2: 按置信度从高到低排序
    std::sort(detectRects.begin(), detectRects.end(),
              [](const DetectRect &a, const DetectRect &b)
              { return a.score > b.score; });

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
            static_cast<int>(box1.xmin * origin_w + 0.5f),
            static_cast<int>(box1.ymin * origin_h + 0.5f),
            static_cast<int>((box1.xmax - box1.xmin) * origin_w + 0.5f),
            static_cast<int>((box1.ymax - box1.ymin) * origin_h + 0.5f));
        det.color = colorPalette[det.class_id];
        det.className = classNames_[det.class_id]; // 或 model_config_.classes[det.class_id]

        objects.push_back(det);

        // 抑制与当前框 IOU > threshold 的其他框
        for (size_t j = i + 1; j < detectRects.size(); ++j)
        {
            if (detectRects[j].classId == -1)
                continue;

            const auto &box2 = detectRects[j];
            float iou = IOU(box1.xmin, box1.ymin, box1.xmax, box1.ymax,
                            box2.xmin, box2.ymin, box2.xmax, box2.ymax);
            if (iou > iouThreshold_)
            {
                detectRects[j].classId = -1; // 标记为已抑制
            }
        }
    }

    return true;
}