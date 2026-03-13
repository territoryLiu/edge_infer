#include "base.h"
#include <algorithm>
#include <cmath>

namespace edge_infer {
namespace tensorrt {

// 工厂函数声明
std::shared_ptr<InferenceEngine> CreateTensorRTEngine();

// 新的构造函数（推荐使用）- 支持依赖注入
TensorRTBase::TensorRTBase(const edge_infer::UnifiedConfig& config, std::shared_ptr<InferenceEngine> engine)
    : InferBase(config, edge_infer::BackendType::TENSORRT)
    , cuda_stream_(nullptr)
    , gpu_input_image_(nullptr)
    , gpu_input_tensor_(nullptr)
    , gpu_affine_matrix_(nullptr)
    , input_image_size_(0)
    , input_tensor_size_(0)
    , cuda_initialized_(false)
    , buffers_allocated_(false)
    , tensorrt_engine_(nullptr)
{
    // 设置引擎
    engine_ = engine;
    // 使用注入的引擎
    if (!engine)
    {
        NN_LOG_ERROR("Injected TensorRT engine is null");
        return;
    }
    
    // 转换为 TensorRT 引擎指针
    tensorrt_engine_ = std::dynamic_pointer_cast<TensorRTEngine>(engine);
    if (!tensorrt_engine_) {
        NN_LOG_ERROR("Failed to cast to TensorRT engine");
        return;
    }
    
    // 引擎已经在 InferBase 中设置，直接使用
    initializeWithEngine();
}

void TensorRTBase::initializeWithEngine()
{

    // 获取输入张量信息
    auto input_attr = engine_->GetInputShapes()[0];
    input_tensor_.attr = input_attr;

    // 使用锁页内存分配输入张量
    cudaError_t cuda_ret = cudaMallocHost(&input_tensor_.data, input_tensor_.attr.size);
    if (cuda_ret != cudaSuccess || !input_tensor_.data) {
        NN_LOG_ERROR("Failed to allocate pinned input tensor memory: %s", cudaGetErrorString(cuda_ret));
        return;
    }
    
    // 获取输出张量信息
    auto output_shapes = engine_->GetOutputShapes();
    for (size_t i = 0; i < output_shapes.size(); i++) {
        tensor_data_s tensor;
        tensor.attr.n_elems = output_shapes[i].n_elems;
        tensor.attr.n_dims = output_shapes[i].n_dims;
        for (int j = 0; j < output_shapes[i].n_dims; j++) {
            tensor.attr.dims[j] = output_shapes[i].dims[j];
        }
        // 输出张量使用 float32 格式
        tensor.attr.type = NN_TENSOR_FLOAT;
        tensor.attr.index = i;
        tensor.attr.size = output_shapes[i].n_elems * sizeof(float);
        // 使用锁页内存分配输出张量
        cuda_ret = cudaMallocHost(&tensor.data, tensor.attr.size);
        if (cuda_ret != cudaSuccess || !tensor.data) {
            NN_LOG_ERROR("Failed to allocate pinned output tensor memory for tensor %zu: %s", i, cudaGetErrorString(cuda_ret));
            // 回滚之前分配的内存
            if (input_tensor_.data) {
                cudaFreeHost(input_tensor_.data);
                input_tensor_.data = nullptr;
            }
            for (auto& prev_tensor : output_tensors_) {
                if (prev_tensor.data) {
                    cudaFreeHost(prev_tensor.data);
                    prev_tensor.data = nullptr;
                }
            }
            return;
        }
        output_tensors_.push_back(tensor);
    }
    
    // 初始化 CUDA 环境和缓冲区
    if (!initializeCudaBuffers()) {
        NN_LOG_ERROR("Failed to initialize CUDA buffers");
        return;
    }
    
    // 设置归一化配置
    if (!setupNormalization()) {
        NN_LOG_ERROR("Failed to setup normalization");
        return;
    }
    
    initialized_ = true;
    NN_LOG_INFO("TensorRTBase initialized successfully");
}

TensorRTBase::~TensorRTBase() {
    // 清理 CUDA 缓冲区
    cleanupCudaBuffers();
    
    // 释放输入张量内存 (锁页内存)
    if (input_tensor_.data) {
        cudaFreeHost(input_tensor_.data);
        input_tensor_.data = nullptr;
    }
    
    // 释放输出张量内存 (锁页内存)
    for (auto& tensor : output_tensors_) {
        if (tensor.data) {
            cudaFreeHost(tensor.data);
            tensor.data = nullptr;
        }
    }
    
    NN_LOG_DEBUG("TensorRTBase destroyed");
}

bool TensorRTBase::initializeCudaBuffers() {
    // 创建 CUDA 流
    cudaError_t cuda_ret = cudaStreamCreate(&cuda_stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to create CUDA stream: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 计算缓冲区大小
    input_image_size_ = modelW_ * modelH_ * 3; // BGR 图像
    input_tensor_size_ = modelW_ * modelH_ * 3 * sizeof(float); // CHW 张量
    
    // 分配 GPU 内存
    cuda_ret = cudaMalloc(&gpu_input_image_, input_image_size_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to allocate GPU input image buffer: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    cuda_ret = cudaMalloc(&gpu_input_tensor_, input_tensor_size_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to allocate GPU input tensor buffer: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    cuda_ret = cudaMalloc(&gpu_affine_matrix_, 6 * sizeof(float));
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to allocate GPU affine matrix buffer: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    buffers_allocated_ = true;
    cuda_initialized_ = true;
    
    NN_LOG_DEBUG("CUDA buffers initialized successfully");
    return true;
}

void TensorRTBase::cleanupCudaBuffers() {
    if (buffers_allocated_) {
        if (gpu_input_image_) {
            cudaFree(gpu_input_image_);
            gpu_input_image_ = nullptr;
        }
        
        if (gpu_input_tensor_) {
            cudaFree(gpu_input_tensor_);
            gpu_input_tensor_ = nullptr;
        }
        
        if (gpu_affine_matrix_) {
            cudaFree(gpu_affine_matrix_);
            gpu_affine_matrix_ = nullptr;
        }
        
        buffers_allocated_ = false;
    }
    
    if (cuda_stream_) {
        cudaStreamDestroy(cuda_stream_);
        cuda_stream_ = nullptr;
    }
    
    cuda_initialized_ = false;
    NN_LOG_DEBUG("CUDA buffers cleaned up");
}

bool TensorRTBase::setupNormalization() {
    // 设置 YOLOv8 标准归一化配置 (RGB 输入, 0-1 范围)
    float mean[3] = {0.0f, 0.0f, 0.0f};
    float std[3] = {1.0f, 1.0f, 1.0f};
    norm_config_ = NormConfig::mean_std(mean, std, 1.0f / 255.0f, ChannelType::SWAP_RB);
    
    NN_LOG_DEBUG("Normalization config setup completed");
    return true;
}

bool TensorRTBase::preprocess(const cv::Mat& img, cv::Mat& image_letterbox) {
    if (img.empty()) {
        NN_LOG_ERROR("Input image is empty");
        return false;
    }
    
    // 保存原始图像尺寸
    origin_w = img.cols;
    origin_h = img.rows;
    
#ifdef USE_CUDA_PROCESS
    // 使用CUDA预处理
    if (!cuda_initialized_ || !buffers_allocated_) {
        NN_LOG_ERROR("CUDA not initialized or buffers not allocated");
        return false;
    }
    
    // 计算仿射变换矩阵（letterbox 缩放）
    affine_matrix_.compute({origin_w, origin_h}, {modelW_, modelH_});
    
    // 将仿射变换矩阵复制到 GPU
    cudaError_t cuda_ret = cudaMemcpyAsync(gpu_affine_matrix_, affine_matrix_.i2d, 
                                          6 * sizeof(float), cudaMemcpyHostToDevice, cuda_stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to copy affine matrix to GPU: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 将输入图像复制到 GPU
    size_t src_image_size = img.rows * img.cols * 3;
    cuda_ret = cudaMemcpyAsync(gpu_input_image_, img.data, src_image_size, 
                              cudaMemcpyHostToDevice, cuda_stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to copy input image to GPU: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 执行 CUDA 预处理（仿射变换 + 归一化）
    CudaPreprocessor::warp_affine_and_normalize(
        gpu_input_image_, img.cols * 3, img.cols, img.rows,
        gpu_input_tensor_, modelW_, modelH_,
        gpu_affine_matrix_, 114, // 灰色填充值
        norm_config_, cuda_stream_
    );
    
    // 同步 CUDA 流
    cuda_ret = cudaStreamSynchronize(cuda_stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("CUDA stream synchronization failed: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 将处理后的张量复制回 CPU（用于推理）
    cuda_ret = cudaMemcpyAsync(input_tensor_.data, gpu_input_tensor_, input_tensor_size_, 
                              cudaMemcpyDeviceToHost, cuda_stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Failed to copy processed tensor to CPU: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 同步确保数据传输完成
    cuda_ret = cudaStreamSynchronize(cuda_stream_);
    if (cuda_ret != cudaSuccess) {
        NN_LOG_ERROR("Final CUDA stream synchronization failed: %s", cudaGetErrorString(cuda_ret));
        return false;
    }
    
    // 设置 letterbox 信息（用于后处理坐标变换）
    float scale_x = static_cast<float>(modelW_) / origin_w;
    float scale_y = static_cast<float>(modelH_) / origin_h;
    float scale = std::min(scale_x, scale_y);
    
    if (scale_x < scale_y) {
        letterBoxInfo_.hor = true;
        letterBoxInfo_.pad = static_cast<int>((modelH_ - origin_h * scale) / 2);
    } else {
        letterBoxInfo_.hor = false;
        letterBoxInfo_.pad = static_cast<int>((modelW_ - origin_w * scale) / 2);
    }
    
    // 创建一个占位符 letterbox 图像（实际处理在 GPU 上完成）
    image_letterbox = cv::Mat::zeros(modelH_, modelW_, CV_8UC3);
#else
    if (!InferBase::preprocess(img, image_letterbox)) {
        NN_LOG_ERROR("CPU preprocessing failed");
        return false;
    }

#endif
    
    return true;
}

} // namespace tensorrt
} // namespace edge_infer