// rknn_engine.h的实现

#include <string.h>
#include "rknn_engine.h"

static unsigned char *load_model(const char *filename, int *model_size)
{
    FILE *fp = fopen(filename, "rb");
    if (fp == nullptr)
    {
        NN_LOG_ERROR("fopen %s fail!", filename);
        return nullptr;
    }
    fseek(fp, 0, SEEK_END);
    int model_len = ftell(fp);
    unsigned char *model = (unsigned char *)malloc(model_len);
    fseek(fp, 0, SEEK_SET);
    if (model_len != fread(model, 1, model_len, fp))
    {
        NN_LOG_ERROR("fread %s fail!", filename);
        free(model);
        return nullptr;
    }
    *model_size = model_len;
    if (fp)
    {
        fclose(fp);
    }
    return model;
}

static void print_tensor_attr(rknn_tensor_attr *attr)
{
    NN_LOG_INFO("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
                "zp=%d, scale=%f",
                attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
                attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
                get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

static rknn_tensor_type rknn_type_convert(tensor_datatype_e type)
{
    switch (type)
    {
    case NN_TENSOR_UINT8:
        return RKNN_TENSOR_UINT8;
    case NN_TENSOR_FLOAT:
        return RKNN_TENSOR_FLOAT32;
    default:
        NN_LOG_ERROR("unsupported nn type: %d\n", type);
        // exit program
        exit(1);
    }
}

static tensor_datatype_e rknn_type_convert(rknn_tensor_type type)
{
    switch (type)
    {
    case RKNN_TENSOR_UINT8:
        return NN_TENSOR_UINT8;
    case RKNN_TENSOR_FLOAT32:
        return NN_TENSOR_FLOAT;
    case RKNN_TENSOR_INT8:
        return NN_TENSOR_INT8;
    case RKNN_TENSOR_FLOAT16:
        return NN_TENSOR_FLOAT16;
    default:
        NN_LOG_ERROR("unsupported rknn type: %d\n", type);
        // exit program
        exit(1);
    }
}

static tensor_attr_s rknn_tensor_attr_convert(const rknn_tensor_attr &attr)
{
    tensor_attr_s shape;
    shape.n_dims = attr.n_dims;
    shape.index = attr.index;
    for (int i = 0; i < attr.n_dims; ++i)
    {
        shape.dims[i] = attr.dims[i];
    }
    shape.size = attr.size;
    shape.n_elems = attr.n_elems;
    // set layout
    shape.layout = NN_TENSOR_NHWC;
    shape.type = rknn_type_convert(attr.type);
    shape.zp = attr.zp;
    shape.scale = attr.scale;
    return shape;
}

static rknn_input tensor_data_to_rknn_input(const tensor_data_s &data)
{
    rknn_input input;
    memset(&input, 0, sizeof(input));
    // set default not passthrough
    input.index = data.attr.index;
    input.type = rknn_type_convert(data.attr.type);
    input.size = data.attr.size;
    input.fmt = RKNN_TENSOR_NHWC;
    input.buf = data.data;
    return input;
}

static void rknn_output_to_tensor_data(const rknn_output &output, tensor_data_s &data)
{
    data.attr.index = output.index;
    data.attr.size = output.size;
    NN_LOG_DEBUG("output size: %d", output.size);
    NN_LOG_DEBUG("output want_float: %d", output.want_float);
    memcpy(data.data, output.buf, output.size);
}

// 析构函数
RKEngine::~RKEngine()
{
    if (ctx_created_)
    {
        rknn_destroy(rknn_ctx_);
        NN_LOG_INFO("rknn context destroyed!");
    }
}

/**
 * @brief 加载模型文件、初始化rknn context、获取rknn版本信息、获取输入输出张量的信息
 * @param model_file 模型文件路径
 * @return nn_error_e 错误码
 */
UnifiedStatus RKEngine::LoadModelFile(const char *model_file)
{
    NN_LOG_INFO("Loading model file: %s", model_file);
    
    int model_len = 0;
    auto model = load_model(model_file, &model_len); // 加载模型文件
    if (model == nullptr)
    {
        NN_LOG_ERROR("load model file %s fail!", model_file);
        return UnifiedStatus::MODEL_LOAD_FAILED;
    }
    
    NN_LOG_INFO("Model loaded successfully, model length: %d bytes", model_len);

    int ret = rknn_init(&rknn_ctx_, model, model_len, 0, NULL);
    if (ret < 0)
    {
        NN_LOG_ERROR("rknn_init fail! ret=%d", ret);
        free(model); // 避免内存泄漏
        return UnifiedStatus::CONTEXT_INIT_FAILED;
    }
    NN_LOG_INFO("rknn_init success!");
    ctx_created_ = true;

    // 获取 RKNN 版本信息
    rknn_sdk_version version;
    ret = rknn_query(rknn_ctx_, RKNN_QUERY_SDK_VERSION, &version, sizeof(rknn_sdk_version));
    if (ret < 0)
    {
        NN_LOG_ERROR("rknn_query fail! ret=%d", ret);
        return UnifiedStatus::UNKNOWN_ERROR; // 使用已定义的错误码
    }
    NN_LOG_INFO("RKNN API version: %s", version.api_version);
    NN_LOG_INFO("RKNN Driver version: %s", version.drv_version);

    // 获取输入输出个数
    rknn_input_output_num io_num;
    ret = rknn_query(rknn_ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC)
    {
        NN_LOG_ERROR("rknn_query fail! ret=%d", ret);
        return UnifiedStatus::UNKNOWN_ERROR; // 使用已定义的错误码
    }
    NN_LOG_INFO("model input num: %d, output num: %d", io_num.n_input, io_num.n_output);

    input_num_ = io_num.n_input;
    output_num_ = io_num.n_output;

    // 查询输入张量属性
    NN_LOG_INFO("input tensors:");
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++)
    {
        input_attrs[i].index = i;
        ret = rknn_query(rknn_ctx_, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            NN_LOG_ERROR("rknn_query input attr fail! ret=%d", ret);
            return UnifiedStatus::UNKNOWN_ERROR; // 使用已定义的错误码
        }
        print_tensor_attr(&(input_attrs[i]));
        in_shapes_.push_back(rknn_tensor_attr_convert(input_attrs[i]));
    }

    // 查询输出张量属性
    NN_LOG_INFO("output tensors:");
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        output_attrs[i].index = i;
        ret = rknn_query(rknn_ctx_, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            NN_LOG_ERROR("rknn_query output attr fail! ret=%d", ret);
            return UnifiedStatus::UNKNOWN_ERROR; // 使用已定义的错误码
        }
        print_tensor_attr(&(output_attrs[i]));
        tensor_attr_s output_shape = rknn_tensor_attr_convert(output_attrs[i]);
        out_shapes_.push_back(output_shape);
    }

    // 所有步骤成功
    return UnifiedStatus::SUCCESS;
}

// 获取输入张量的形状
const std::vector<tensor_attr_s> &RKEngine::GetInputShapes()
{
    return in_shapes_;
}

// 获取输出张量的形状
const std::vector<tensor_attr_s> &RKEngine::GetOutputShapes()
{
    return out_shapes_;
}

/**
 * @brief 运行模型，获得推理结果
 * @param inputs 输入张量
 * @param outputs 输出张量
 * @param want_float 是否需要float类型的输出
 * @return nn_error_e 错误码
 */
UnifiedStatus RKEngine::Run(std::vector<tensor_data_s> &inputs, std::vector<tensor_data_s> &outputs, bool want_float)
{
    // 检查输入数量是否匹配（现在只支持单个输入）
    if (inputs.size() != input_num_)
    {
        NN_LOG_ERROR("This Run function only supports single input! input_num_=%d", input_num_);
        return UnifiedStatus::INPUT_DATA_MISMATCH;
    }

    // 检查输出张量的数量是否匹配
    if (outputs.size() != output_num_)
    {
        NN_LOG_ERROR("outputs num not match! outputs.size()=%ld, output_num_=%d", outputs.size(), output_num_);
        return UnifiedStatus::OUTPUT_DATA_MISMATCH;
    }

    // // 保存输入数据到文件
    // FILE *input_file = fopen("input_data.txt", "w");
    // if (input_file != nullptr)
    // {
    //     fprintf(input_file, "Input data:\n");
    //     for (size_t i = 0; i < inputs[0].attr.size; ++i)
    //     {
    //         if (inputs[0].attr.type == NN_TENSOR_FLOAT)
    //         {
    //             fprintf(input_file, "%f ", ((float *)inputs[0].data)[i]);
    //         }
    //         else if (inputs[0].attr.type == NN_TENSOR_UINT8)
    //         {
    //             fprintf(input_file, "%d ", ((unsigned char *)inputs[0].data)[i]);
    //         }
    //         else
    //         {
    //             fprintf(input_file, "%d ", ((int *)inputs[0].data)[i]);
    //         }
    //         // 每10个元素换行，便于阅读
    //         if ((i + 1) % 10 == 0)
    //         {
    //             fprintf(input_file, "\n");
    //         }
    //     }
    //     fclose(input_file);
    //     NN_LOG_INFO("Input data saved to input_data.txt");
    // }
    // else
    // {
    //     NN_LOG_ERROR("Failed to create input_data.txt");
    // }

    // 设置rknn inputs
    rknn_input rknn_inputs[input_num_];
    for (int i = 0; i < inputs.size(); i++)
    {
        // 将自定义的tensor_data_s转换为rknn_input
        rknn_inputs[i] = tensor_data_to_rknn_input(inputs[i]);
    }
    int ret = rknn_inputs_set(rknn_ctx_, (uint32_t)inputs.size(), rknn_inputs);
    if (ret < 0)
    {
        NN_LOG_ERROR("rknn_inputs_set fail! ret=%d", ret);
        return UnifiedStatus::UNKNOWN_ERROR; // 使用已定义的错误码
    }

    // 推理
    NN_LOG_DEBUG("rknn running...");
    ret = rknn_run(rknn_ctx_, nullptr);
    if (ret < 0)
    {
        NN_LOG_ERROR("rknn_run fail! ret=%d", ret);
        return UnifiedStatus::UNKNOWN_ERROR; // 使用已定义的错误码
    }

    // 获得输出
    rknn_output rknn_outputs[output_num_];
    memset(rknn_outputs, 0, sizeof(rknn_outputs));
    for (int i = 0; i < output_num_; ++i)
    {
        rknn_outputs[i].want_float = want_float ? 1 : 0;
        // NN_LOG_INFO("rknn_outputs[%d].want_float = %d", i, rknn_outputs[i].want_float);
    }
    ret = rknn_outputs_get(rknn_ctx_, output_num_, rknn_outputs, NULL);
    if (ret < 0)
    {
        printf("rknn_outputs_get fail! ret=%d\n", ret);
        NN_LOG_ERROR("rknn_outputs_get fail! ret=%d", ret);
        return UnifiedStatus::UNKNOWN_ERROR; // 使用已定义的错误码
    }

    NN_LOG_DEBUG("output num: %d", output_num_);
    // copy rknn outputs to tensor_data_s
    for (int i = 0; i < output_num_; ++i)
    {
        // 将rknn_output转换为自定义的tensor_data_s
        rknn_output_to_tensor_data(rknn_outputs[i], outputs[i]);
        NN_LOG_DEBUG("output[%d] size=%d", i, outputs[i].attr.size);
        
        // // 保存输出数据到文件
        // char filename[64];
        // snprintf(filename, sizeof(filename), "output_data_%d.txt", i);
        // FILE *output_file = fopen(filename, "w");
        // if (output_file != nullptr)
        // {
        //     fprintf(output_file, "Output data [%d]:\n", i);
        //     for (size_t j = 0; j < outputs[i].attr.size; ++j)
        //     {
        //         if (outputs[i].attr.type == NN_TENSOR_FLOAT)
        //         {
        //             fprintf(output_file, "%f ", ((float *)outputs[i].data)[j]);
        //         }
        //         else if (outputs[i].attr.type == NN_TENSOR_UINT8)
        //         {
        //             fprintf(output_file, "%d ", ((unsigned char *)outputs[i].data)[j]);
        //         }
        //         else
        //         {
        //             fprintf(output_file, "%d ", ((int *)outputs[i].data)[j]);
        //         }
        //         // 每10个元素换行，便于阅读
        //         if ((j + 1) % 10 == 0)
        //         {
        //             fprintf(output_file, "\n");
        //         }
        //     }
        //     fclose(output_file);
        //     NN_LOG_INFO("Output data saved to %s", filename);
        // }
        // else
        // {
        //     NN_LOG_ERROR("Failed to create %s", filename);
        // }
        
        free(rknn_outputs[i].buf); // 释放缓存
    }
    return UnifiedStatus::SUCCESS;
}

// 获取后端类型
edge_infer::BackendType RKEngine::getBackendType() const
{
    return edge_infer::BackendType::RKNN;
}

// 检查是否已初始化
bool RKEngine::isInitialized() const
{
    return ctx_created_;
}

// 创建RKNN引擎
std::shared_ptr<InferenceEngine> CreateRKInferBase()
{
    return std::make_shared<RKEngine>();
}
