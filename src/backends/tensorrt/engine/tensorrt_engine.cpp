/**
 * @file tensorrt_engine.cpp
 * @brief TensorRT推理引擎实现
 * @author AI Assistant
 * @date 2025
 */

#include "tensorrt_engine.h"
#include <iostream>
#include <cassert>

namespace edge_infer {
namespace tensorrt {

TensorRTEngine::TensorRTEngine() 
    : logger_(TensorRTLogger::getInstance())
    , runtime_(nullptr)
    , engine_(nullptr)
    , context_(nullptr)
    , stream_(nullptr)
    , initialized_(false)
    , num_inputs_(0)
    , num_outputs_(0) {

    // 初始化CUDA环境
    if (!initializeCuda()) {
        NN_LOG_ERROR("Failed to initialize CUDA environment");
        return;
    }
    
    // 创建TensorRT运行时
    runtime_.reset(nvinfer1::createInferRuntime(*logger_), 
                   [](nvinfer1::IRuntime* rt) { if (rt) rt->destroy(); });
    
    if (!runtime_) {
        NN_LOG_ERROR("Failed to create TensorRT runtime");
        // 清理CUDA流
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        return;
    }
}

TensorRTEngine::~TensorRTEngine() {
    // 释放GPU内存绑定
    deallocateBindings();
    
    // 清理CUDA流
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    
    // TensorRT对象会被shared_ptr自动清理
    context_.reset();
    engine_.reset();
    runtime_.reset();
    logger_.reset();
    
    initialized_ = false;
    NN_LOG_INFO("TensorRTEngine destroyed");
}

edge_infer::UnifiedStatus TensorRTEngine::LoadModelFile(const char* modelPath) {
    if (!modelPath) {
        NN_LOG_ERROR("Model path is null");
        return edge_infer::UnifiedStatus::MODEL_INVALID;
    }
    
    NN_LOG_INFO("Loading TensorRT engine from: %s", modelPath);
    
    // 读取引擎文件
    std::ifstream file(modelPath, std::ios::binary);
    if (!file.is_open()) {
        NN_LOG_ERROR("Failed to open engine file: %s", modelPath);
        return edge_infer::UnifiedStatus::MODEL_LOAD_FAILED;
    }
    
    // 获取文件大小
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    if (size == 0) {
        NN_LOG_ERROR("Engine file is empty: %s", modelPath);
        return edge_infer::UnifiedStatus::MODEL_INVALID;
    }
    
    // 读取文件内容
    std::vector<char> engine_data(size);
    if (!file.read(engine_data.data(), size)) {
        NN_LOG_ERROR("Failed to read engine file content: %s", modelPath);
        return edge_infer::UnifiedStatus::MODEL_LOAD_FAILED;
    }
    file.close();
    
    if (!runtime_) {
        NN_LOG_ERROR("TensorRT runtime is not initialized");
        return edge_infer::UnifiedStatus::ENGINE_NOT_INITIALIZED;
    }
    
    // 反序列化引擎
    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), size),
                  [](nvinfer1::ICudaEngine* engine) { if (engine) engine->destroy(); });
    
    if (!engine_) {
        NN_LOG_ERROR("Failed to deserialize TensorRT engine");
        return edge_infer::UnifiedStatus::MODEL_LOAD_FAILED;
    }
    
    // 创建执行上下文
    context_.reset(engine_->createExecutionContext(),
                   [](nvinfer1::IExecutionContext* ctx) { if (ctx) ctx->destroy(); });
    
    if (!context_) {
        NN_LOG_ERROR("Failed to create TensorRT execution context");
        return edge_infer::UnifiedStatus::CONTEXT_INIT_FAILED;
    }
    
    // 获取输入输出数量
    num_inputs_ = 0;
    num_outputs_ = 0;
    int num_bindings = engine_->getNbBindings();
    
    for (int i = 0; i < num_bindings; ++i) {
        if (engine_->bindingIsInput(i)) {
            num_inputs_++;
        } else {
            num_outputs_++;
        }
    }
    
    NN_LOG_INFO("Engine loaded: %d inputs, %d outputs", num_inputs_, num_outputs_);
    
    // 分配GPU内存绑定
    if (!allocateBindings()) {
        NN_LOG_ERROR("Failed to allocate GPU memory bindings");
        return edge_infer::UnifiedStatus::DEVICE_ERROR;
    }
    
    // 预计算输入输出属性
    input_attrs_.clear();
    output_attrs_.clear();
    
    for (int i = 0; i < num_bindings; ++i) {
        auto dims = engine_->getBindingDimensions(i);
        auto data_type = engine_->getBindingDataType(i);
        
        tensor_attr_s attr = {};
        attr.index = i;
        attr.n_dims = dims.nbDims;
        
        // 计算各维度大小和总元素数
        attr.n_elems = 1;
        for (int j = 0; j < dims.nbDims && j < 4; ++j) {
            if (dims.d[j] <= 0) {
                NN_LOG_ERROR("Invalid dimension %d at index %d for binding %d", dims.d[j], j, i);
                return edge_infer::UnifiedStatus::MODEL_INVALID;
            }
            attr.dims[j] = dims.d[j];
            attr.n_elems *= dims.d[j];
        }
        
        if (dims.nbDims > 4) {
            NN_LOG_WARNING("Tensor has more than 4 dimensions (%d), only first 4 will be used", dims.nbDims);
        }
        
        attr.type = convertTensorRTDataType(data_type);
        attr.size = attr.n_elems * nn_tensor_type_to_size(attr.type);
        attr.layout = NN_TENSOR_NCHW; // TensorRT默认使用NCHW
        attr.zp = 0;
        attr.scale = 1.0f;
        
        if (engine_->bindingIsInput(i)) {
            input_attrs_.push_back(attr);
        } else {
            output_attrs_.push_back(attr);
        }
    }
    
    initialized_ = true;
    NN_LOG_INFO("TensorRT engine loaded successfully");
    return edge_infer::UnifiedStatus::SUCCESS;
}

const std::vector<tensor_attr_s> &TensorRTEngine::GetInputShapes() {
    if (!initialized_) {
        NN_LOG_ERROR("Engine not initialized");
        static std::vector<tensor_attr_s> empty_shapes;
        return empty_shapes;
    }
    
    return input_attrs_;
}

const std::vector<tensor_attr_s> &TensorRTEngine::GetOutputShapes() {
    if (!initialized_) {
        NN_LOG_ERROR("Engine not initialized");
        static std::vector<tensor_attr_s> empty_shapes;
        return empty_shapes;
    }
    
    return output_attrs_;
}

edge_infer::UnifiedStatus TensorRTEngine::Run(std::vector<tensor_data_s>& inputs, 
                                                     std::vector<tensor_data_s>& outputs, 
                                                     bool want_float) {
    if (!initialized_) {
        NN_LOG_ERROR("Engine not initialized");
        return edge_infer::UnifiedStatus::ENGINE_NOT_INITIALIZED;
    }
    
    if (inputs.size() != static_cast<size_t>(num_inputs_)) {
        NN_LOG_ERROR("Input count mismatch: expected %d, got %zu", num_inputs_, inputs.size());
        return edge_infer::UnifiedStatus::INPUT_DATA_MISMATCH;
    }
    
    if (outputs.size() != static_cast<size_t>(num_outputs_)) {
        NN_LOG_ERROR("Output count mismatch: expected %d, got %zu", num_outputs_, outputs.size());
        return edge_infer::UnifiedStatus::OUTPUT_DATA_MISMATCH;
    }
    
    // 验证输入数据
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].data) {
            NN_LOG_ERROR("Input tensor %zu data pointer is null", i);
            return edge_infer::UnifiedStatus::INPUT_DATA_MISMATCH;
        }
        NN_LOG_DEBUG("Input tensor %zu: data=%p, size=%zu", i, inputs[i].data, inputs[i].attr.size);
    }
    
    // 验证输出数据
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (!outputs[i].data) {
            NN_LOG_ERROR("Output tensor %zu data pointer is null", i);
            return edge_infer::UnifiedStatus::OUTPUT_DATA_MISMATCH;
        }
        NN_LOG_DEBUG("Output tensor %zu: data=%p, size=%zu", i, outputs[i].data, outputs[i].attr.size);
    }
    
    // 复制输入数据到GPU
    int input_idx = 0;
    int output_idx = 0;
    int num_bindings = engine_->getNbBindings();
    
    NN_LOG_DEBUG("Number of bindings: %d, inputs: %d, outputs: %d", num_bindings, num_inputs_, num_outputs_);
    
    for (int i = 0; i < num_bindings; ++i) {
        bool is_input = engine_->bindingIsInput(i);
        NN_LOG_DEBUG("Binding %d: is_input=%s", i, is_input ? "true" : "false");
        
        if (is_input) {
            if (input_idx >= static_cast<int>(inputs.size())) {
                NN_LOG_ERROR("Input index out of range: %d >= %zu", input_idx, inputs.size());
                return edge_infer::UnifiedStatus::INPUT_DATA_MISMATCH;
            }
            
            NN_LOG_DEBUG("Copying input %d to binding %d: data=%p, size=%zu, binding=%p", 
                        input_idx, i, inputs[input_idx].data, inputs[input_idx].attr.size, bindings_[i]);
            
            // 检查指针有效性
            if (!bindings_[i]) {
                NN_LOG_ERROR("Binding %d GPU memory is null", i);
                return edge_infer::UnifiedStatus::DEVICE_ERROR;
            }
            
            if (!inputs[input_idx].data) {
                NN_LOG_ERROR("Input %d data pointer is null", input_idx);
                return edge_infer::UnifiedStatus::INPUT_DATA_MISMATCH;
            }
            
            // 复制输入数据到GPU
            cudaError_t cuda_ret = cudaMemcpyAsync(bindings_[i], 
                                                  inputs[input_idx].data,
                                                  inputs[input_idx].attr.size,
                                                  cudaMemcpyHostToDevice,
                                                  stream_);
            if (cuda_ret != cudaSuccess) {
                NN_LOG_ERROR("Failed to copy input data to GPU: %s", cudaGetErrorString(cuda_ret));
                return edge_infer::UnifiedStatus::DEVICE_ERROR;
            }
            input_idx++;
        }
    }
    
    // 执行推理
    NN_LOG_DEBUG("Executing TensorRT inference...");
    bool success = context_->enqueueV2(bindings_.data(), stream_, nullptr);
    if (!success) {
        NN_LOG_ERROR("TensorRT inference execution failed");
        return edge_infer::UnifiedStatus::RUNTIME_ERROR;
    }
    
    // 复制输出数据回CPU
    output_idx = 0;
    NN_LOG_DEBUG("Copying output data back to CPU...");
    for (int i = 0; i < num_bindings; ++i) {
        bool is_input = engine_->bindingIsInput(i);
        NN_LOG_DEBUG("Processing binding %d: is_input=%s", i, is_input ? "true" : "false");
        
        if (!is_input) {
            if (output_idx >= static_cast<int>(outputs.size())) {
                NN_LOG_ERROR("Output index out of range: %d >= %zu", output_idx, outputs.size());
                return edge_infer::UnifiedStatus::OUTPUT_DATA_MISMATCH;
            }
            
            NN_LOG_DEBUG("Copying output %d from binding %d: data=%p, size=%zu, binding=%p", 
                        output_idx, i, outputs[output_idx].data, outputs[output_idx].attr.size, bindings_[i]);
            
            // 检查指针有效性
            if (!bindings_[i]) {
                NN_LOG_ERROR("Binding %d GPU memory is null", i);
                return edge_infer::UnifiedStatus::DEVICE_ERROR;
            }
            
            if (!outputs[output_idx].data) {
                NN_LOG_ERROR("Output %d data pointer is null", output_idx);
                return edge_infer::UnifiedStatus::OUTPUT_DATA_MISMATCH;
            }
            
            // 复制输出数据回CPU
            cudaError_t cuda_ret = cudaMemcpyAsync(outputs[output_idx].data,
                                                  bindings_[i],
                                                  outputs[output_idx].attr.size,
                                                  cudaMemcpyDeviceToHost,
                                                  stream_);
            if (cuda_ret != cudaSuccess) {
                NN_LOG_ERROR("Failed to copy output data from GPU: %s", cudaGetErrorString(cuda_ret));
                return edge_infer::UnifiedStatus::DEVICE_ERROR;
            }
            output_idx++;
        }
    }
    
    // 同步CUDA流
    cudaError_t cuda_ret = cudaStreamSynchronize(stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to synchronize CUDA stream: %s", cudaGetErrorString(cuda_ret));
        return edge_infer::UnifiedStatus::DEVICE_ERROR;
    }
    
    return edge_infer::UnifiedStatus::SUCCESS;
}

edge_infer::BackendType TensorRTEngine::getBackendType() const {
    return edge_infer::BackendType::TENSORRT;
}

bool TensorRTEngine::isInitialized() const {
    return initialized_;
}

bool TensorRTEngine::initializeCuda() {
    // 检查CUDA设备
    int device_count = 0;
    cudaError_t cuda_ret = cudaGetDeviceCount(&device_count);
    if (cuda_ret != cudaSuccess || device_count == 0) {
        NN_LOG_ERROR("No CUDA devices found: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 获取设备属性
    cudaDeviceProp prop;
    cuda_ret = cudaGetDeviceProperties(&prop, 0);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to get CUDA device properties: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    NN_LOG_INFO("CUDA device: %s, compute capability: %d.%d", 
                prop.name, prop.major, prop.minor);
    
    // 创建CUDA流
    cuda_ret = cudaStreamCreate(&stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to create CUDA stream: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    return true;
}

bool TensorRTEngine::allocateBindings() {
    if (!engine_) {
        NN_LOG_ERROR("Engine is null");
        return false;
    }
    
    int num_bindings = engine_->getNbBindings();
    bindings_.resize(num_bindings);
    binding_sizes_.resize(num_bindings);
    
    for (int i = 0; i < num_bindings; ++i) {
        auto dims = engine_->getBindingDimensions(i);
        auto data_type = engine_->getBindingDataType(i);
        
        // 计算内存大小
        size_t size = 1;
        for (int j = 0; j < dims.nbDims; ++j) {
            if (dims.d[j] <= 0) {
                NN_LOG_ERROR("Invalid dimension %d at index %d for binding %d", dims.d[j], j, i);
                return false;
            }
            size *= dims.d[j];
        }
        size *= getDataTypeSize(data_type);
        
        if (size == 0) {
            NN_LOG_ERROR("Calculated zero size for binding %d", i);
            return false;
        }
        
        binding_sizes_[i] = size;
        
        // 分配GPU内存
        cudaError_t cuda_ret = cudaMalloc(&bindings_[i], size);
        if (cuda_ret != cudaSuccess) {
            NN_LOG_ERROR("Failed to allocate GPU memory for binding %d: %s", 
                        i, cudaGetErrorString(cuda_ret));
            // 清理已分配的内存
            for (int j = 0; j < i; ++j) {
                if (bindings_[j]) {
                    cudaFree(bindings_[j]);
                    bindings_[j] = nullptr;
                }
            }
            return false;
        }
        
        NN_LOG_DEBUG("Allocated %zu bytes for binding %d", size, i);
    }
    
    return true;
}

void TensorRTEngine::deallocateBindings() {
    for (size_t i = 0; i < bindings_.size(); ++i) {
        if (bindings_[i]) {
            cudaFree(bindings_[i]);
            bindings_[i] = nullptr;
        }
    }
    bindings_.clear();
    binding_sizes_.clear();
}

tensor_datatype_e TensorRTEngine::convertTensorRTDataType(nvinfer1::DataType trt_type) {
    switch (trt_type) {
        case nvinfer1::DataType::kFLOAT:
            return NN_TENSOR_FLOAT;
        case nvinfer1::DataType::kHALF:
            return NN_TENSOR_FLOAT16;
        case nvinfer1::DataType::kINT8:
            return NN_TENSOR_INT8;
        case nvinfer1::DataType::kUINT8:
            return NN_TENSOR_UINT8;
        default:
            NN_LOG_WARNING("Unsupported TensorRT data type, defaulting to FLOAT");
            return NN_TENSOR_FLOAT;
    }
}

size_t TensorRTEngine::getDataTypeSize(nvinfer1::DataType data_type) {
    switch (data_type) {
        case nvinfer1::DataType::kFLOAT:
            return sizeof(float);
        case nvinfer1::DataType::kHALF:
            return sizeof(uint16_t);
        case nvinfer1::DataType::kINT8:
            return sizeof(int8_t);
        case nvinfer1::DataType::kUINT8:
            return sizeof(uint8_t);
        case nvinfer1::DataType::kINT32:
            return sizeof(int32_t);
        default:
            NN_LOG_WARNING("Unknown TensorRT data type %d, defaulting to float size", static_cast<int>(data_type));
            return sizeof(float);
    }
}

} // namespace tensorrt
} // namespace edge_infer