#include "ascend_engine.h"
#include "AclLiteUtils.h" // 假设 ACLLITE_OK, ACLLITE_ERROR 等定义在此
#include "AclLiteError.h"
#include <cstring>
#include <exception>
#include "acl/acl.h" // 确保包含 ACL 头文件


AscendEngine::AscendEngine() : initialized_(false), deviceId_(0) // 假设使用设备 0
{
    // 构造函数中不进行 ACL 操作
}

AscendEngine::~AscendEngine()
{
    if (initialized_)
    {
        initialized_ = false;
        model_.DestroyResource();
    }

    // 销毁为该引擎实例创建的 Context
    if (context_ != nullptr)
    {
        aclrtDestroyContext(context_);
        context_ = nullptr;
        printf("Destroyed ACL Context for AscendEngine instance.\n");
    }
}

// // bool AscendEngine::PrintModelIOInfo() - 此函数未在头文件中声明，暂时注释掉
// {
//     for (int i = 0; i < 2; ++i)
//     {
//         size_t inputSize = model_.GetModelInputSize(i);
//         if (inputSize == 0)
//             break;
//         NN_LOG_INFO("Model Input[%d] Size: %zu bytes", i, inputSize);
//     }
// 
// 
//     std::vector<ModelOutputInfo> outputInfos;
//     if (model_.GetModelOutputInfo(outputInfos) != ACLLITE_OK)
//     {
//         NN_LOG_ERROR("Failed to get model output info.");
//         return false;
//     }
// 
//     for (size_t i = 0; i < outputInfos.size(); ++i)
//     {
//         const auto &info = outputInfos[i];
//         const aclmdlIODims &dims = info.dims;
//         size_t elemCount = 1;
//         for (size_t j = 0; j < dims.dimCount; ++j)
//         {
//             elemCount *= dims.dims[j];
//         }
// 
//         size_t elemSize = GetDataTypeSize(info.dataType);
//         size_t totalSize = elemCount * elemSize;
// 
//         std::cout << "Output[" << i << "] name: " << (info.name ? info.name : "null")
//                   << ", shape: [";
//         for (size_t j = 0; j < dims.dimCount; ++j)
//         {
//             std::cout << dims.dims[j];
//             if (j != dims.dimCount - 1)
//                 std::cout << "x";
//         }
//         std::cout << "], dataType: " << info.dataType
//                   << ", total size: " << totalSize << " bytes" << std::endl;
//     }
// 
//     return true;
// }
// 
UnifiedStatus AscendEngine::LoadModelFile(const char *model_file)
{
    aclError ret = aclrtCreateContext(&context_, deviceId_);
    if (ret != ACL_SUCCESS)
    {
        NN_LOG_ERROR("Failed to create ACL context for engine, error code: %d", ret);
        return UnifiedStatus::ASCEND_CONTEXT_ERROR;
    }
    NN_LOG_INFO("Created ACL Context for AscendEngine instance.");

    if (model_.Init(model_file) != ACLLITE_OK)
    {
        NN_LOG_ERROR("Failed to load model file: %s", model_file);
        return UnifiedStatus::ASCEND_MODEL_ERROR;
    }

    // 获取模型输入输出信息
    if (!initializeModelShapes()) {
        NN_LOG_ERROR("Failed to initialize model shapes");
        return UnifiedStatus::INITIALIZATION_FAILED;
    }

    initialized_ = true;
    NN_LOG_INFO("Successfully loaded model file: %s", model_file);
    return UnifiedStatus::SUCCESS;
}

UnifiedStatus AscendEngine::Run(std::vector<tensor_data_s> &inputs, std::vector<tensor_data_s> &outputs, bool want_float)
{
    if (!initialized_)
    {
        NN_LOG_ERROR("AscendEngine not initialized before Run.");
        return UnifiedStatus::ENGINE_NOT_INITIALIZED;
    }

    aclError setCtxRet = aclrtSetCurrentContext(context_);
    if (setCtxRet != ACL_SUCCESS)
    {
        NN_LOG_ERROR("Runtime failed to set ACL context for engine, error code: %d", setCtxRet);
        aclrtDestroyContext(context_);
        context_ = nullptr;
        return UnifiedStatus::ASCEND_CONTEXT_ERROR;
    }

    // 创建模型输入
    if (model_.CreateInput(inputs[0].data, inputs[0].attr.size) != ACLLITE_OK)
    {
        NN_LOG_ERROR("Failed to create model input.");
        return UnifiedStatus::ASCEND_INPUT_SET_FAIL;
    }

    // 执行推理
    std::vector<InferenceOutput> model_outputs;
    if (model_.Execute(model_outputs) != ACL_SUCCESS)
    {
        NN_LOG_ERROR("Failed to execute model inference.");
        return UnifiedStatus::ASCEND_RUNTIME_ERROR;
    }

    // 复制输出数据
    if (!model_outputs.empty() && outputs.size() > 0)
    {
        memcpy(outputs[0].data, static_cast<float *>(model_outputs[0].data.get()), outputs[0].attr.size);
    }
    if (model_outputs.size() > 1 && outputs.size() > 1)
    {
        memcpy(outputs[1].data, static_cast<float *>(model_outputs[1].data.get()), outputs[1].attr.size);
    }

    return UnifiedStatus::SUCCESS;
}

// 获取后端类型
edge_infer::BackendType AscendEngine::getBackendType() const
{
    return edge_infer::BackendType::ASCEND;
}

// 检查是否已初始化
bool AscendEngine::isInitialized() const
{
    return initialized_;
}

std::shared_ptr<InferBase> CreateAscendEngine()
{
    // 确保全局ACL已初始化
    static bool global_init = false;
    if (!global_init)
    {
        if (InitGlobalAcl() == UnifiedStatus::SUCCESS)
        {
            global_init = true;

            // 注册程序退出时的清理函数
            static bool cleanup_registered = false;
            if (!cleanup_registered)
            {
                std::atexit(ReleaseGlobalAcl);
                cleanup_registered = true;
            }
        }
    }

    return std::make_shared<AscendEngine>();
}

const std::vector<tensor_attr_s> &AscendEngine::GetInputShapes()
{
    return input_shapes_;
}

const std::vector<tensor_attr_s> &AscendEngine::GetOutputShapes()
{
    return output_shapes_;
}

bool AscendEngine::initializeModelShapes()
{
    if (!initialized_) {
        NN_LOG_ERROR("Model not loaded yet");
        return false;
    }

    // 清空现有的形状信息
    input_shapes_.clear();
    output_shapes_.clear();

    try {
        // 获取输入信息
        size_t input_count = model_.GetInputNum();
        for (size_t i = 0; i < input_count; ++i) {
            tensor_attr_s input_attr = {};
            input_attr.index = static_cast<uint32_t>(i);
            
            // 获取输入大小
            size_t input_size = model_.GetModelInputSize(i);
            input_attr.size = static_cast<uint32_t>(input_size);
            
            // 设置默认属性（Ascend模型通常使用NHWC格式）
            input_attr.layout = NN_TENSOR_NHWC;
            input_attr.type = NN_TENSOR_FLOAT;
            input_attr.zp = 0;
            input_attr.scale = 1.0f;
            
            // 对于Ascend，我们需要从模型中获取具体的维度信息
            // 这里设置一个默认的4维张量，实际应用中需要根据具体模型调整
            input_attr.n_dims = 4;
            input_attr.dims[0] = 1;  // batch size
            input_attr.dims[1] = 224; // height (默认值)
            input_attr.dims[2] = 224; // width (默认值)
            input_attr.dims[3] = 3;   // channels
            input_attr.n_elems = input_attr.dims[0] * input_attr.dims[1] * 
                                 input_attr.dims[2] * input_attr.dims[3];
            
            input_shapes_.push_back(input_attr);
        }

        // 获取输出信息
        std::vector<ModelOutputInfo> output_infos;
        if (model_.GetModelOutputInfo(output_infos) == ACLLITE_OK) {
            for (size_t i = 0; i < output_infos.size(); ++i) {
                const auto &info = output_infos[i];
                tensor_attr_s output_attr = {};
                output_attr.index = static_cast<uint32_t>(i);
                
                // 从Ascend模型输出信息中获取维度
                const aclmdlIODims &dims = info.dims;
                output_attr.n_dims = static_cast<uint32_t>(dims.dimCount);
                
                output_attr.n_elems = 1;
                for (size_t j = 0; j < dims.dimCount && j < 4; ++j) {
                    output_attr.dims[j] = static_cast<uint32_t>(dims.dims[j]);
                    output_attr.n_elems *= output_attr.dims[j];
                }
                
                // 设置数据类型和大小
                output_attr.type = NN_TENSOR_FLOAT; // 默认为float
                output_attr.size = output_attr.n_elems * sizeof(float);
                output_attr.layout = NN_TENSOR_NHWC;
                output_attr.zp = 0;
                output_attr.scale = 1.0f;
                
                output_shapes_.push_back(output_attr);
            }
        } else {
            NN_LOG_WARNING("Failed to get model output info, using default output shape");
            // 设置默认输出形状
            tensor_attr_s default_output = {};
            default_output.index = 0;
            default_output.n_dims = 2;
            default_output.dims[0] = 1;
            default_output.dims[1] = 1000; // 默认分类输出
            default_output.n_elems = 1000;
            default_output.size = 1000 * sizeof(float);
            default_output.type = NN_TENSOR_FLOAT;
            default_output.layout = NN_TENSOR_NHWC;
            default_output.zp = 0;
            default_output.scale = 1.0f;
            output_shapes_.push_back(default_output);
        }

        NN_LOG_INFO("Initialized model shapes: %zu inputs, %zu outputs", 
                   input_shapes_.size(), output_shapes_.size());
        return true;
        
    } catch (const std::exception& e) {
        NN_LOG_ERROR("Exception while initializing model shapes: %s", e.what());
        return false;
    }
}