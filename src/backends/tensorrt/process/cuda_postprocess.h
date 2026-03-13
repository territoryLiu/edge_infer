#pragma once

#include <cuda_runtime.h>

namespace edge_infer {
namespace tensorrt {


// Constants for detection processing
const int NUM_BOX_ELEMENT = 8; // left, top, right, bottom, confidence, class, keepflag, row_index
const int MAX_IMAGE_BOXES = 1024;

/**
 * CUDA-based post-processing for detection results
 */
class CudaPostprocessor {
public:
    /**
     * Decode YOLO detection results and apply NMS (unified interface)
     * @param predictions Raw model predictions
     * @param num_boxes Number of detection boxes
     * @param num_classes Number of object classes
     * @param output_cdim Output channel dimension
     * @param confidence_threshold Confidence threshold for filtering
     * @param nms_threshold NMS IoU threshold
     * @param transform_matrix Inverse transformation matrix for coordinate mapping
     * @param output_array Output detection array (count + boxes)
     * @param max_boxes Maximum number of output boxes
     * @param yolo_type YOLO model type
     * @param stream CUDA stream for async execution
     */
    static void decode_and_nms(
        float* predictions, int num_boxes, int num_classes, int output_cdim,
        float confidence_threshold, float nms_threshold,
        float* transform_matrix, float* output_array,
        int max_boxes, cudaStream_t stream = nullptr);
        
    /**
     * Decode YOLOv8 detection results specifically
     * @param predictions Raw model predictions
     * @param num_boxes Number of detection boxes
     * @param num_classes Number of object classes
     * @param output_cdim Output channel dimension
     * @param confidence_threshold Confidence threshold for filtering
     * @param transform_matrix Inverse transformation matrix for coordinate mapping
     * @param output_array Output detection array (count + boxes)
     * @param max_boxes Maximum number of output boxes
     * @param stream CUDA stream for async execution
     */
    static void decode_yolo_v8(
        float* predictions, int num_boxes, int num_classes, int output_cdim,
        float confidence_threshold, float* transform_matrix,
        float* output_array, int max_boxes, cudaStream_t stream = nullptr);
        
    /**
     * Decode common YOLO detection results (V3, V5, V7, X)
     * @param predictions Raw model predictions
     * @param num_boxes Number of detection boxes
     * @param num_classes Number of object classes
     * @param output_cdim Output channel dimension
     * @param confidence_threshold Confidence threshold for filtering
     * @param transform_matrix Inverse transformation matrix for coordinate mapping
     * @param output_array Output detection array (count + boxes)
     * @param max_boxes Maximum number of output boxes
     * @param stream CUDA stream for async execution
     */
    static void decode_yolo_common(
        float* predictions, int num_boxes, int num_classes, int output_cdim,
        float confidence_threshold, float* transform_matrix,
        float* output_array, int max_boxes, cudaStream_t stream = nullptr);
        
    /**
     * Apply Non-Maximum Suppression
     * @param output_array Detection array (count + boxes)
     * @param max_boxes Maximum number of boxes
     * @param nms_threshold NMS IoU threshold
     * @param stream CUDA stream for async execution
     */
    static void apply_nms(
        float* output_array, int max_boxes, float nms_threshold,
        cudaStream_t stream = nullptr);

    /**
     * Batch processing support - decode multiple images
     * @param predictions Raw model predictions for batch
     * @param batch_size Number of images in batch
     * @param num_boxes Number of detection boxes per image
     * @param num_classes Number of object classes
     * @param output_cdim Output channel dimension
     * @param confidence_threshold Confidence threshold for filtering
     * @param nms_threshold NMS IoU threshold
     * @param transform_matrices Inverse transformation matrices for each image
     * @param output_arrays Output detection arrays for each image
     * @param max_boxes Maximum number of output boxes per image
     * @param yolo_type YOLO model type
     * @param stream CUDA stream for async execution
     */
    static void decode_and_nms_batch(
        float* predictions, int batch_size, int num_boxes, int num_classes, int output_cdim,
        float confidence_threshold, float nms_threshold,
        float* transform_matrices, float* output_arrays,
        int max_boxes, cudaStream_t stream = nullptr);
};

} // namespace tensorrt
} // namespace edge_infer