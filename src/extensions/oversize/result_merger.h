#ifndef RESULT_MERGER_H
#define RESULT_MERGER_H

#include <vector>
#include <unordered_set>
#include <opencv2/opencv.hpp>
#include "image_slicer.h"
#include "compatibility/unified_result.h"

namespace oversize {

class ResultMerger {
public:
    /**
     * @brief 构造函数
     * @param iou_threshold NMS的IOU阈值
     * @param filter_edge 是否过滤边缘检测结果
     * @param edge_threshold 边缘阈值（像素）
     * @param min_area 最小面积阈值
     */
    ResultMerger(float iou_threshold = 0.45f, 
                bool filter_edge = true,
                int edge_threshold = 3,
                int min_area = 0);
    
    /**
     * @brief 合并多个切片的检测结果
     * @param slice_results 各切片的检测结果
     * @param slice_infos 切片信息
     * @param large_object_classes 大目标类别集合
     * @param class_names 所有类别名称
     * @return 合并后的检测结果
     */
    std::vector<Detection> merge(const std::vector<std::vector<Detection>>& slice_results,
                                const std::vector<SliceInfo>& slice_infos,
                                const std::unordered_set<std::string>& large_object_classes,
                                const std::vector<std::string>& class_names);
    
    /**
     * @brief 设置合并参数
     * @param iou_threshold NMS的IOU阈值
     * @param filter_edge 是否过滤边缘检测结果
     * @param edge_threshold 边缘阈值（像素）
     * @param min_area 最小面积阈值
     */
    void setMergeParams(float iou_threshold, bool filter_edge,
                        int edge_threshold, int min_area);

private:
    /**
     * @brief 边缘过滤
     * @param detections 检测结果
     * @param slice_info 切片信息
     * @return 过滤后的检测结果
     */
    std::vector<Detection> edgeFilter(const std::vector<Detection>& detections,
                                     const SliceInfo& slice_info);
    
    /**
     * @brief 非极大值抑制
     * @param detections 检测结果
     * @param large_object_classes 大目标类别集合
     * @param class_names 所有类别名称
     * @return NMS后的检测结果
     */
    std::vector<Detection> nonMaximumSuppression(const std::vector<Detection>& detections,
                                               const std::unordered_set<std::string>& large_object_classes,
                                               const std::vector<std::string>& class_names);
    
    /**
     * @brief 合并边缘大目标
     * @param detections 检测结果
     * @return 合并后的检测结果
     */
    std::vector<Detection> mergeEdgeObjects(const std::vector<Detection>& detections);

    float iou_threshold_;    // NMS的IOU阈值
    bool filter_edge_;       // 是否过滤边缘检测结果
    int edge_threshold_;     // 边缘阈值（像素）
    int min_area_;           // 最小面积阈值
};

} // namespace oversize

#endif // RESULT_MERGER_H