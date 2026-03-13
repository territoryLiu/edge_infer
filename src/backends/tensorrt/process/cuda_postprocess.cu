#include "cuda_postprocess.h"
#include "yolo_decoder.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <algorithm>
#include <cstdio>
#include <cmath>

namespace edge_infer {
namespace tensorrt {

#define GPU_BLOCK_THREADS 512

#define checkRuntime(call)                                                                 \
  do                                                                                       \
  {                                                                                        \
    auto ___call__ret_code__ = (call);                                                     \
    if (___call__ret_code__ != cudaSuccess)                                                \
    {                                                                                      \
      printf("CUDA Runtime error💥 %s # %s, code = %s [ %d ]\n", #call,                   \
           cudaGetErrorString(___call__ret_code__), cudaGetErrorName(___call__ret_code__), \
           ___call__ret_code__);                                                           \
      abort();                                                                             \
    }                                                                                      \
  } while (0)

#define checkKernel(...)                 \
  do                                     \
  {                                      \
    {                                    \
      (__VA_ARGS__);                     \
    }                                    \
    checkRuntime(cudaPeekAtLastError()); \
  } while (0)

// Utility functions
static __host__ __device__ void affine_project(float* matrix, float x, float y, float* ox, float* oy) {
    *ox = matrix[0] * x + matrix[1] * y + matrix[2];
    *oy = matrix[3] * x + matrix[4] * y + matrix[5];
}

static __device__ float box_iou(float aleft, float atop, float aright, float abottom, 
                                float bleft, float btop, float bright, float bbottom) {
    float cleft = max(aleft, bleft);
    float ctop = max(atop, btop);
    float cright = min(aright, bright);
    float cbottom = min(abottom, bbottom);

    float c_area = max(cright - cleft, 0.0f) * max(cbottom - ctop, 0.0f);
    if (c_area == 0.0f)
        return 0.0f;

    float a_area = max(0.0f, aright - aleft) * max(0.0f, abottom - atop);
    float b_area = max(0.0f, bright - bleft) * max(0.0f, bbottom - btop);
    return c_area / (a_area + b_area - c_area);
}

static dim3 grid_dims(int numJobs) {
    int numBlockThreads = numJobs < GPU_BLOCK_THREADS ? numJobs : GPU_BLOCK_THREADS;
    return dim3(((numJobs + numBlockThreads - 1) / (float)numBlockThreads));
}

static dim3 block_dims(int numJobs) {
    return numJobs < GPU_BLOCK_THREADS ? numJobs : GPU_BLOCK_THREADS;
}

// CUDA Kernels
static __global__ void decode_kernel_v8(float* predict, int num_bboxes, int num_classes,
                                        int output_cdim, float confidence_threshold,
                                        float* invert_affine_matrix, float* parray,
                                        int MAX_IMAGE_BOXES) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= num_bboxes)
        return;

    float* pitem = predict + output_cdim * position;
    float* class_confidence = pitem + 4;
    float confidence = *class_confidence++;
    int label = 0;
    for (int i = 1; i < num_classes; ++i, ++class_confidence) {
        if (*class_confidence > confidence) {
            confidence = *class_confidence;
            label = i;
        }
    }
    if (confidence < confidence_threshold)
        return;

    // parray = count, box1,box2,box3
    // atomicAdd ->count +=1
    //  old_count
    int index = atomicAdd(parray, 1);
    if (index >= MAX_IMAGE_BOXES)
        return;

    float cx = *pitem++;
    float cy = *pitem++;
    float width = *pitem++;
    float height = *pitem++;
    float left = cx - width * 0.5f;
    float top = cy - height * 0.5f;
    float right = cx + width * 0.5f;
    float bottom = cy + height * 0.5f;
    affine_project(invert_affine_matrix, left, top, &left, &top);
    affine_project(invert_affine_matrix, right, bottom, &right, &bottom);

    float* pout_item = parray + 1 + index * NUM_BOX_ELEMENT;
    *pout_item++ = left;
    *pout_item++ = top;
    *pout_item++ = right;
    *pout_item++ = bottom;
    *pout_item++ = confidence;
    *pout_item++ = label;
    *pout_item++ = 1; // 1 = keep, 0 = ignore
    *pout_item++ = position;
}

static __global__ void decode_kernel_common(float* predict, int num_bboxes, int num_classes,
                                           int output_cdim, float confidence_threshold,
                                           float* invert_affine_matrix, float* parray,
                                           int MAX_IMAGE_BOXES) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= num_bboxes)
        return;

    float* pitem = predict + output_cdim * position;
    float objectness = pitem[4];
    if (objectness < confidence_threshold)
        return;

    float* class_confidence = pitem + 5;
    float confidence = *class_confidence++;
    int label = 0;
    for (int i = 1; i < num_classes; ++i, ++class_confidence) {
        if (*class_confidence > confidence) {
            confidence = *class_confidence;
            label = i;
        }
    }

    confidence *= objectness;
    if (confidence < confidence_threshold)
        return;

    int index = atomicAdd(parray, 1);
    if (index >= MAX_IMAGE_BOXES)
        return;

    float cx = *pitem++;
    float cy = *pitem++;
    float width = *pitem++;
    float height = *pitem++;
    float left = cx - width * 0.5f;
    float top = cy - height * 0.5f;
    float right = cx + width * 0.5f;
    float bottom = cy + height * 0.5f;
    affine_project(invert_affine_matrix, left, top, &left, &top);
    affine_project(invert_affine_matrix, right, bottom, &right, &bottom);

    float* pout_item = parray + 1 + index * NUM_BOX_ELEMENT;
    *pout_item++ = left;
    *pout_item++ = top;
    *pout_item++ = right;
    *pout_item++ = bottom;
    *pout_item++ = confidence;
    *pout_item++ = label;
    *pout_item++ = 1; // 1 = keep, 0 = ignore
}

static __global__ void fast_nms_kernel(float* bboxes, int MAX_IMAGE_BOXES, float threshold) {
    int position = (blockDim.x * blockIdx.x + threadIdx.x);
    int count = min((int)*bboxes, MAX_IMAGE_BOXES);
    if (position >= count)
        return;

    // left, top, right, bottom, confidence, class, keepflag
    float* pcurrent = bboxes + 1 + position * NUM_BOX_ELEMENT;
    for (int i = 0; i < count; ++i) {
        float* pitem = bboxes + 1 + i * NUM_BOX_ELEMENT;
        if (i == position || pcurrent[5] != pitem[5])
            continue;

        if (pitem[4] >= pcurrent[4]) {
            // Only keep a bounding box with the same confidence level at the same location
            if (pitem[4] == pcurrent[4] && i < position)
                continue;

            float iou = box_iou(pcurrent[0], pcurrent[1], pcurrent[2], pcurrent[3], 
                               pitem[0], pitem[1], pitem[2], pitem[3]);

            if (iou > threshold) {
                pcurrent[6] = 0; // 1=keep, 0=ignore
                return;
            }
        }
    }
}

// Optimized NMS kernel with improved memory access patterns
static __global__ void optimized_nms_kernel(float* bboxes, int MAX_IMAGE_BOXES, float threshold) {
    int position = (blockDim.x * blockIdx.x + threadIdx.x);
    int count = min((int)*bboxes, MAX_IMAGE_BOXES);
    if (position >= count)
        return;

    // Current detection
    float* pcurrent = bboxes + 1 + position * NUM_BOX_ELEMENT;
    
    // Skip if already suppressed
    if (pcurrent[6] == 0)
        return;

    float current_conf = pcurrent[4];
    int current_class = (int)pcurrent[5];
    
    // Compare with all other detections
    for (int i = 0; i < count; ++i) {
        if (i == position)
            continue;
            
        float* pitem = bboxes + 1 + i * NUM_BOX_ELEMENT;
        
        // Skip if different class or already suppressed
        if ((int)pitem[5] != current_class || pitem[6] == 0)
            continue;

        // Only suppress if other detection has higher confidence
        // or same confidence but lower index (for deterministic results)
        if (pitem[4] > current_conf || (pitem[4] == current_conf && i < position)) {
            float iou = box_iou(pcurrent[0], pcurrent[1], pcurrent[2], pcurrent[3], 
                               pitem[0], pitem[1], pitem[2], pitem[3]);

            if (iou > threshold) {
                pcurrent[6] = 0; // Suppress current detection
                return;
            }
        }
    }
}

// Memory optimization utilities
static __device__ void warp_reduce_max(float* sdata, int tid) {
    if (blockDim.x >= 64) sdata[tid] = fmaxf(sdata[tid], sdata[tid + 32]);
    if (blockDim.x >= 32) sdata[tid] = fmaxf(sdata[tid], sdata[tid + 16]);
    if (blockDim.x >= 16) sdata[tid] = fmaxf(sdata[tid], sdata[tid + 8]);
    if (blockDim.x >= 8) sdata[tid] = fmaxf(sdata[tid], sdata[tid + 4]);
    if (blockDim.x >= 4) sdata[tid] = fmaxf(sdata[tid], sdata[tid + 2]);
    if (blockDim.x >= 2) sdata[tid] = fmaxf(sdata[tid], sdata[tid + 1]);
}

// Optimized class confidence finding using shared memory
static __device__ void find_max_class_optimized(float* class_scores, int num_classes, 
                                               float* max_conf, int* max_label) {
    *max_conf = class_scores[0];
    *max_label = 0;
    
    // Unroll loop for common class counts for better performance
    if (num_classes == 80) { // COCO dataset
        #pragma unroll 8
        for (int i = 1; i < num_classes; ++i) {
            if (class_scores[i] > *max_conf) {
                *max_conf = class_scores[i];
                *max_label = i;
            }
        }
    } else {
        for (int i = 1; i < num_classes; ++i) {
            if (class_scores[i] > *max_conf) {
                *max_conf = class_scores[i];
                *max_label = i;
            }
        }
    }
}

// Performance monitoring kernel (for debugging and optimization)
static __global__ void performance_monitor_kernel(float* predictions, int num_boxes, 
                                                 int num_classes, float* timing_info) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid != 0) return;
    
    clock_t start = clock();
    
    // Simulate some work
    volatile float sum = 0.0f;
    for (int i = 0; i < 1000; ++i) {
        sum += predictions[i % num_boxes];
    }
    
    clock_t end = clock();
    timing_info[0] = (float)(end - start);
}

// Implementation of public methods
void CudaPostprocessor::decode_yolo_v8(
    float* predictions, int num_boxes, int num_classes, int output_cdim,
    float confidence_threshold, float* transform_matrix,
    float* output_array, int max_boxes, cudaStream_t stream) {
    
    // Use the specialized YOLOv8 decoder with optimized kernels
    YoloV8Decoder::decode(predictions, num_boxes, num_classes,
                         confidence_threshold, transform_matrix,
                         output_array, max_boxes, stream);
}

void CudaPostprocessor::decode_yolo_common(
    float* predictions, int num_boxes, int num_classes, int output_cdim,
    float confidence_threshold, float* transform_matrix,
    float* output_array, int max_boxes, cudaStream_t stream) {
    
    // Use the specialized common YOLO decoder with optimized kernels
    YoloCommonDecoder::decode(predictions, num_boxes, num_classes,
                             confidence_threshold, transform_matrix,
                             output_array, max_boxes, stream);
}

void CudaPostprocessor::apply_nms(
    float* output_array, int max_boxes, float nms_threshold,
    cudaStream_t stream) {
    
    auto grid = grid_dims(max_boxes);
    auto block = block_dims(max_boxes);
    
    // Use optimized NMS kernel with improved memory access patterns
    checkKernel(optimized_nms_kernel<<<grid, block, 0, stream>>>(
        output_array, max_boxes, nms_threshold));
}

void CudaPostprocessor::decode_and_nms(
    float* predictions, int num_boxes, int num_classes, int output_cdim,
    float confidence_threshold, float nms_threshold,
    float* transform_matrix, float* output_array,
    int max_boxes, cudaStream_t stream) {
    
    // 直接使用YOLOv8解码器，因为当前只支持YOLOv8
    YoloV8Decoder::decode_and_nms(predictions, num_boxes, num_classes,
                                 confidence_threshold, nms_threshold,
                                 transform_matrix, output_array, max_boxes, stream);
}

void CudaPostprocessor::decode_and_nms_batch(
    float* predictions, int batch_size, int num_boxes, int num_classes, int output_cdim,
    float confidence_threshold, float nms_threshold,
    float* transform_matrices, float* output_arrays,
    int max_boxes, cudaStream_t stream) {
    
    // 直接使用YOLOv8批处理解码器，因为当前只支持YOLOv8
    YoloV8Decoder::decode_and_nms_batch(predictions, batch_size, num_boxes, num_classes,
                                       confidence_threshold, nms_threshold,
                                       transform_matrices, output_arrays, max_boxes, stream);
}

} // namespace tensorrt
} // namespace edge_infer