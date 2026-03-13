#include "ascend/task/base.h"
#include "compatibility/unified_status.h"
#include <algorithm>
#include <cmath>

// Forward declaration
std::shared_ptr<InferenceEngine> CreateAscendEngine();

// 新的构造函数（推荐使用）- 支持依赖注入
AscendBase::AscendBase(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine)
    : InferBase(config, engine)
{
    // 使用注入的引擎
    if (!engine)
    {
        NN_LOG_ERROR("Injected Ascend engine is null");
        return;
    }
    
    // 引擎已经在 InferBase 中设置，直接使用
    initializeWithEngine();
}

void AscendBase::initializeWithEngine()
{
    // 加载模型
    auto ret = engine_->LoadModelFile(model_config_.model_file.c_str());
    if (ret != UnifiedStatus::SUCCESS)
    {
        NN_LOG_ERROR("Ascend model load model file failed");
        return; 
    }

    initialized_ = true;

    // === 初始化输入 tensor ===
    if (!InitInputTensor())
    {
        NN_LOG_ERROR("Failed to initialize input tensor");
        return;
    }

    // === 初始化输出 tensors ===
    if (model_config_.model_task == "detection")
    {
        model_task_ = TaskType::DETECT;
        output_tensors_.resize(1);
        if (!InitDetectionOutput())
        {
            NN_LOG_ERROR("Failed to initialize detection output tensor");
            return;
        }
    }
    else if (model_config_.model_task == "segmentation")
    { // 明确判断
        model_task_ = TaskType::SEGMENT;
        output_tensors_.resize(2);
        if (!InitSegmentationOutput())
        {
            NN_LOG_ERROR("Failed to initialize segmentation output tensors");
            return;
        }
    }
    else
    {
        NN_LOG_ERROR("Unsupported model task: %s", model_config_.model_task.c_str());
        return;
    }
}

// --- 私有辅助函数：初始化输入 Tensor ---
bool AscendBase::InitInputTensor()
{
    auto &attr = input_tensor_.attr;

    attr.n_dims = 4;
    attr.index = 0;
    attr.type = NN_TENSOR_FLOAT;
    attr.layout = NN_TENSOR_NCHW;
    attr.dims[0] = 1; // batch
    attr.dims[1] = 3; // channels
    attr.dims[2] = modelH_;
    attr.dims[3] = modelW_;

    attr.n_elems = attr.dims[0] * attr.dims[1] * attr.dims[2] * attr.dims[3];
    attr.size = attr.n_elems * nn_tensor_type_to_size(attr.type);

    input_tensor_.data = malloc(attr.size);
    if (!input_tensor_.data)
    {
        NN_LOG_ERROR("Failed to allocate memory for input tensor");
        return false;
    }

    return true;
}

// --- 私有辅助函数：初始化检测输出 ---
bool AscendBase::InitDetectionOutput()
{
    auto &attr = output_tensors_[0].attr;

    attr.n_dims = 3;
    attr.index = 0;
    attr.type = NN_TENSOR_FLOAT;
    attr.dims[0] = 1; // batch
    attr.dims[1] = class_num_ + 4;
    attr.dims[2] = CalculateTotalMapSize(); // 所有 feature map 网格总数

    attr.n_elems = attr.dims[0] * attr.dims[1] * attr.dims[2];
    attr.size = attr.n_elems * nn_tensor_type_to_size(attr.type);

    output_tensors_[0].data = malloc(attr.size);
    if (!output_tensors_[0].data)
    {
        NN_LOG_ERROR("Failed to allocate memory for detection output tensor");
        return false;
    }

    return true;
}

// --- 私有辅助函数：初始化分割输出 ---
bool AscendBase::InitSegmentationOutput()
{
    // Output 0: bbox + cls + mask coefficients
    auto &attr0 = output_tensors_[0].attr;
    attr0.n_dims = 3;
    attr0.index = 0;
    attr0.type = NN_TENSOR_FLOAT;
    attr0.dims[0] = 1;
    attr0.dims[1] = class_num_ + 4 + 32; // 4 bbox, C classes, 32 mask coeffs
    attr0.dims[2] = CalculateTotalMapSize();

    attr0.n_elems = attr0.dims[0] * attr0.dims[1] * attr0.dims[2];
    attr0.size = attr0.n_elems * nn_tensor_type_to_size(attr0.type);

    output_tensors_[0].data = malloc(attr0.size);
    if (!output_tensors_[0].data)
    {
        NN_LOG_ERROR("Failed to allocate memory for segmentation output tensor 0");
        return false;
    }

    // Output 1: mask protos [1, 32, H/4, W/4]
    auto &attr1 = output_tensors_[1].attr;
    const int proto_h = modelH_ / 4;
    const int proto_w = modelW_ / 4;

    attr1.n_dims = 4;
    attr1.index = 1;
    attr1.type = NN_TENSOR_FLOAT;
    attr1.dims[0] = 1;
    attr1.dims[1] = 32;
    attr1.dims[2] = proto_h;
    attr1.dims[3] = proto_w;

    attr1.n_elems = attr1.dims[0] * attr1.dims[1] * attr1.dims[2] * attr1.dims[3];
    attr1.size = attr1.n_elems * nn_tensor_type_to_size(attr1.type);

    output_tensors_[1].data = malloc(attr1.size);
    if (!output_tensors_[1].data)
    {
        NN_LOG_ERROR("Failed to allocate memory for segmentation output tensor 1");
        free(output_tensors_[0].data); // 避免内存泄漏
        output_tensors_[0].data = nullptr;
        return false;
    }

    return true;
}

int AscendBase::CalculateTotalMapSize() const
{
    int total = 0;
    for (int i = 0; i < 3; ++i)
    {
        total += mapSize[i][0] * mapSize[i][1];
    }
    return total;
}

#ifdef ENABLE_AIPP
bool AscendBase::preprocess(const cv::Mat &img, cv::Mat &image_letterbox)
{
    // 该函数仅用于生成 AIPP 输入所需的 letterboxed 图像
    // AIPP 会自动处理：BGR→RGB、/255、HWC→CHW

    int img_w = img.cols;
    int img_h = img.rows;
    int input_w = model_config_.model_input_size[1]; // 目标宽
    int input_h = model_config_.model_input_size[0]; // 目标高

    // 等比缩放
    float scale = std::min(float(input_w) / img_w, float(input_h) / img_h);
    int new_w = static_cast<int>(img_w * scale);
    int new_h = static_cast<int>(img_h * scale);

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    // 计算 padding（居中）
    int pad_w = input_w - new_w;
    int pad_h = input_h - new_h;
    int pad_left = pad_w / 2;
    int pad_top = pad_h / 2;

    // 填充为灰色 (114, 114, 114) —— YOLO 标准
    cv::copyMakeBorder(resized, image_letterbox,
                       pad_top, pad_h - pad_top,
                       pad_left, pad_w - pad_left,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    // 保存 letterbox 信息，用于后处理（如还原 bbox 坐标）
    letterBoxInfo_.hor = (pad_w > pad_h);  // 水平方向填充？
    letterBoxInfo_.pad = letterBoxInfo_.hor ? pad_left : pad_top;

    origin_w = img_w;
    origin_h = img_h;

    return true;
}
#endif // ENABLE_AIPP

bool AscendBase::postprocess(const std::vector<tensor_data_s> &outputs, std::vector<Detection> &objects)
{
    // 基础后处理，子类需要重写
    return true;
}

bool AscendBase::run(const cv::Mat &img, std::vector<Detection> &objects)
{
    // 基础后处理，子类需要重写
    return true;
}


