#include "backends/rknn/task/base.h"
#include "compatibility/unified_status.h"
#include "backends/rknn/engine/rknn_engine.h"
#include <algorithm>
#include <cmath>

// Forward declaration
std::shared_ptr<InferenceEngine> CreateRKInferBase();


// 新的构造函数（推荐使用）- 支持依赖注入
RknnBase::RknnBase(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine)
    : InferBase(config, edge_infer::BackendType::RKNN)
{
    // 设置引擎
    engine_ = engine;
    
    // 使用注入的引擎
    if (!engine)
    {
        NN_LOG_ERROR("Injected RKNN engine is null");
        return;
    }
    
    // 引擎已经在 InferBase 中设置，直接使用
    initializeWithEngine();
}

void RknnBase::initializeWithEngine()
{
    // get input tensor
    auto input_shapes = engine_->GetInputShapes();

    // 初始化输入张量
    input_tensor_.attr = input_shapes[0];
    input_tensor_.attr.index = 0; // 设置索引为0
    input_tensor_.attr.type = NN_TENSOR_UINT8;  // 关键，这时候要指定数据为 uint8
    input_tensor_.data = malloc(input_tensor_.attr.size);

    auto output_shapes = engine_->GetOutputShapes();

    for (int i = 0; i < output_shapes.size(); i++)
    {
        tensor_data_s tensor;
        tensor.attr.n_elems = output_shapes[i].n_elems;
        tensor.attr.n_dims = output_shapes[i].n_dims;
        for (int j = 0; j < output_shapes[i].n_dims; j++)
        {
            tensor.attr.dims[j] = output_shapes[i].dims[j];
        }
        // output tensor needs to be float32
        tensor.attr.type = want_float_ ? NN_TENSOR_FLOAT : output_shapes[i].type;
        // NN_LOG_INFO("want_float_ is %d Output tensor[%d] type: %d", want_float_, i, tensor.attr.type);
        tensor.attr.index = 0;
        tensor.attr.size = output_shapes[i].n_elems * nn_tensor_type_to_size(tensor.attr.type);
        tensor.data = malloc(tensor.attr.size);
        output_tensors_.push_back(tensor);
        out_zps_.push_back(output_shapes[i].zp);
        out_scales_.push_back(output_shapes[i].scale);
    }

    initialized_ = true;

    // Initialize meshgrid, strides, input_w, input_h, mapSize based on model config
    headNum = model_config_.mapSize.size();
    strides = {8, 16, 32}; // 假设 strides 是固定的
    modelW_ = model_config_.model_input_size[1];
    modelH_ = model_config_.model_input_size[0];
    mapSize = model_config_.mapSize;
    confThreshold_ = model_config_.conf;
    iouThreshold_ = model_config_.iou;
    class_num_ = model_config_.classes.size();
    
    // Initialize meshgrid after setting headNum
    meshgrid = GenerateMeshgrid();
}

RknnBase::~RknnBase()
{
    // release input tensor and output tensor
    NN_LOG_DEBUG("release input tensor");
    if (input_tensor_.data != nullptr)
    {
        free(input_tensor_.data);
        input_tensor_.data = nullptr;
    }
    NN_LOG_DEBUG("release output tensor");
    for (auto &tensor : output_tensors_)
    {
        if (tensor.data != nullptr)
        {
            free(tensor.data);
            tensor.data = nullptr;
        }
    }
}

std::vector<float> RknnBase::GenerateMeshgrid()
{
    std::vector<float> meshgrid;

    if (headNum == 0)
    {
        NN_LOG_ERROR("=== yolov8 Meshgrid  Generate failed! headNum is 0");
        return meshgrid;
    }

    for (int index = 0; index < headNum; index++)
    {
        NN_LOG_DEBUG("mapSize[%d]: [%d, %d]", index, mapSize[index][0], mapSize[index][1]);
        for (int i = 0; i < mapSize[index][0]; i++)
        {
            for (int j = 0; j < mapSize[index][1]; j++)
            {
                meshgrid.push_back(float(j + 0.5));
                meshgrid.push_back(float(i + 0.5));
            }
        }
    }

    return meshgrid;
}

#ifdef ENABLE_RGA

// extern LetterBoxInfo letterbox_rga(const cv::Mat &, cv::Mat &, float ratio);
// extern void cvimg2tensor_rga(const cv::Mat &, int w, int h, Tensor &tensor);

bool RknnBase::preprocess(const cv::Mat &img, cv::Mat &result)
{
    float ratio = static_cast<float>(model_config_.model_input_size[1]) /
                  model_config_.model_input_size[0];

    letterbox_rga(img, result, ratio);
    cvimg2tensor_rga(result,
                     model_config_.model_input_size[1],
                     model_config_.model_input_size[0],
                     input_tensor_); // 假设 input_tensor_ 是成员
    return true;
}

#endif // ENABLE_RGA

