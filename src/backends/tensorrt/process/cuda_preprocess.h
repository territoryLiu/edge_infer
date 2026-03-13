#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace edge_infer {
namespace tensorrt {

/**
 * Normalization configuration
 */
enum class NormType {
    NONE = 0,
    MEAN_STD = 1,    // (x * alpha - mean) / std
    ALPHA_BETA = 2   // x * alpha + beta
};

enum class ChannelType {
    NONE = 0,
    SWAP_RB = 1      // Swap R and B channels (RGB <-> BGR)
};

struct NormConfig {
    float mean[3];
    float std[3];
    float alpha, beta;
    NormType type;
    ChannelType channel_type;

    // Factory methods for common configurations
    static NormConfig mean_std(const float mean[3], const float std[3], 
                              float alpha = 1.0f / 255.0f, 
                              ChannelType channel_type = ChannelType::NONE);
    
    static NormConfig alpha_beta(float alpha, float beta = 0.0f, 
                                ChannelType channel_type = ChannelType::NONE);
    
    static NormConfig none();
};

/**
 * Affine transformation matrix helper
 */
struct AffineMatrix {
    float i2d[6]; // image to dst(network), 2x3 matrix
    float d2i[6]; // dst to image, 2x3 matrix

    /**
     * Compute affine transformation matrices for letterbox scaling
     * @param from Source image dimensions (width, height)
     * @param to Target dimensions (width, height)
     */
    void compute(const std::pair<int, int>& from, const std::pair<int, int>& to);
};

/**
 * CUDA-based image preprocessing with batch processing support
 * 
 * Example usage:
 * ```cpp
 * // Setup normalization for YOLOv8 (RGB input, 0-1 range)
 * auto norm = NormConfig::alpha_beta(1.0f / 255.0f, 0.0f, ChannelType::SWAP_RB);
 * 
 * // Compute affine transformation for letterbox scaling
 * AffineMatrix affine;
 * affine.compute({image_width, image_height}, {model_width, model_height});
 * 
 * // Single image preprocessing
 * CudaPreprocessor::warp_affine_and_normalize(
 *     src_image_gpu, image_width * 3, image_width, image_height,
 *     dst_tensor_gpu, model_width, model_height,
 *     affine.i2d, 114, norm, cuda_stream);
 * 
 * // Batch preprocessing
 * CudaPreprocessor::warp_affine_and_normalize_batch(
 *     src_batch_gpu, line_sizes, widths, heights,
 *     dst_batch_gpu, model_width, model_height,
 *     transform_matrices, 114, norm, batch_size, cuda_stream);
 * ```
 */
class CudaPreprocessor {
public:
    /**
     * Perform warp affine transformation and normalization with bilinear interpolation
     * @param src Source image data (uint8_t, BGR format)
     * @param src_line_size Source image line size (width * channels)
     * @param src_width Source image width
     * @param src_height Source image height
     * @param dst Destination tensor data (float, CHW format)
     * @param dst_width Destination tensor width
     * @param dst_height Destination tensor height
     * @param transform_matrix 2x3 affine transformation matrix
     * @param const_value Constant value for out-of-bounds pixels
     * @param norm Normalization configuration
     * @param stream CUDA stream for async execution
     */
    static void warp_affine_and_normalize(
        uint8_t* src, int src_line_size, int src_width, int src_height,
        float* dst, int dst_width, int dst_height,
        float* transform_matrix, uint8_t const_value,
        const NormConfig& norm, cudaStream_t stream = nullptr);

    /**
     * Batch processing: warp affine transformation and normalization for multiple images
     * @param src_batch Array of source image pointers (uint8_t*, BGR format)
     * @param src_line_sizes Array of source image line sizes
     * @param src_widths Array of source image widths
     * @param src_heights Array of source image heights
     * @param dst_batch Destination tensor data for all images (float, CHW format)
     * @param dst_width Destination tensor width (same for all images)
     * @param dst_height Destination tensor height (same for all images)
     * @param transform_matrices Array of 2x3 affine transformation matrices (batch_size * 6)
     * @param const_value Constant value for out-of-bounds pixels
     * @param norm Normalization configuration
     * @param batch_size Number of images in batch
     * @param stream CUDA stream for async execution
     */
    static void warp_affine_and_normalize_batch(
        uint8_t** src_batch, int* src_line_sizes, int* src_widths, int* src_heights,
        float* dst_batch, int dst_width, int dst_height,
        float* transform_matrices, uint8_t const_value,
        const NormConfig& norm, int batch_size, cudaStream_t stream = nullptr);

    /**
     * Simple resize and normalization (without letterbox)
     * @param src Source image data (uint8_t, BGR format)
     * @param src_width Source image width
     * @param src_height Source image height
     * @param dst Destination tensor data (float, CHW format)
     * @param dst_width Destination tensor width
     * @param dst_height Destination tensor height
     * @param norm Normalization configuration
     * @param stream CUDA stream for async execution
     */
    static void resize_and_normalize(
        uint8_t* src, int src_width, int src_height,
        float* dst, int dst_width, int dst_height,
        const NormConfig& norm, cudaStream_t stream = nullptr);

    /**
     * Color space conversion and normalization (HWC to CHW)
     * @param src Source image data (uint8_t, BGR format)
     * @param dst Destination tensor data (float, CHW format)
     * @param width Image width
     * @param height Image height
     * @param norm Normalization configuration
     * @param stream CUDA stream for async execution
     */
    static void convert_color_space(
        uint8_t* src, float* dst, int width, int height,
        const NormConfig& norm, cudaStream_t stream = nullptr);

    /**
     * Perform warp affine transformation for single channel (grayscale)
     * @param src Source image data (uint8_t)
     * @param src_line_size Source image line size
     * @param src_width Source image width
     * @param src_height Source image height
     * @param dst Destination image data (uint8_t)
     * @param dst_width Destination image width
     * @param dst_height Destination image height
     * @param transform_matrix 2x3 affine transformation matrix
     * @param const_value Constant value for out-of-bounds pixels
     * @param stream CUDA stream for async execution
     */
    static void warp_affine_bilinear(
        uint8_t* src, int src_line_size, int src_width, int src_height,
        uint8_t* dst, int dst_width, int dst_height,
        float* transform_matrix, uint8_t const_value,
        cudaStream_t stream = nullptr);

    /**
     * Calculate required memory size for preprocessing operations
     * @param src_width Source image width
     * @param src_height Source image height
     * @param dst_width Destination tensor width
     * @param dst_height Destination tensor height
     * @return Required memory size in bytes
     */
    static size_t calculate_workspace_size(int src_width, int src_height, 
                                         int dst_width, int dst_height);

    /**
     * Calculate required memory size for batch preprocessing operations
     * @param batch_size Number of images in batch
     * @param src_width Source image width
     * @param src_height Source image height
     * @param dst_width Destination tensor width
     * @param dst_height Destination tensor height
     * @return Required memory size in bytes
     */
    static size_t calculate_batch_workspace_size(int batch_size, int src_width, int src_height,
                                                int dst_width, int dst_height);

    /**
     * Warmup CUDA kernels to reduce first-call latency
     * @param dst_width Destination tensor width
     * @param dst_height Destination tensor height
     * @param stream CUDA stream for async execution
     */
    static void warmup_kernels(int dst_width, int dst_height, cudaStream_t stream = nullptr);

    /**
     * Check if memory pointer is properly aligned for optimal performance
     * @param ptr Memory pointer to check
     * @param alignment Required alignment in bytes (default: 256)
     * @return True if properly aligned
     */
    static bool check_memory_alignment(void* ptr, size_t alignment = 256);

    /**
     * Optimize memory access patterns for better performance
     * @param src Source image data
     * @param src_width Source image width
     * @param src_height Source image height
     * @param dst Destination tensor data
     * @param dst_width Destination tensor width
     * @param dst_height Destination tensor height
     * @param stream CUDA stream for async execution
     */
    static void optimize_memory_access_pattern(
        uint8_t* src, int src_width, int src_height,
        float* dst, int dst_width, int dst_height,
        cudaStream_t stream = nullptr);

    /**
     * Calculate optimal CUDA block and grid sizes for given image dimensions
     * @param dst_width Destination tensor width
     * @param dst_height Destination tensor height
     * @param block Output block dimensions
     * @param grid Output grid dimensions
     */
    static void get_optimal_block_size(int dst_width, int dst_height, 
                                      dim3& block, dim3& grid);
};

} // namespace tensorrt
} // namespace edge_infer