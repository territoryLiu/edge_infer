#include "result_merger.h"
#include <algorithm>
#include <mutex>
#include <thread>
#include <set>

namespace oversize {

ResultMerger::ResultMerger(float iou_threshold, bool filter_edge,
                         int edge_threshold, int min_area)
    : iou_threshold_(iou_threshold), filter_edge_(filter_edge),
      edge_threshold_(edge_threshold), min_area_(min_area) {}

std::vector<Detection> ResultMerger::merge(
    const std::vector<std::vector<Detection>>& slice_results,
    const std::vector<SliceInfo>& slice_infos,
    const std::unordered_set<std::string>& large_object_classes,
    const std::vector<std::string>& class_names) {
    
    std::vector<Detection> all_detections;
    
    // 1. 处理每个切片的结果，应用边缘过滤
    for (size_t i = 0; i < slice_results.size(); ++i) {
        std::vector<Detection> filtered = edgeFilter(slice_results[i], slice_infos[i]);
        all_detections.insert(all_detections.end(), filtered.begin(), filtered.end());
    }
    
    // 2. 合并边缘大目标
    std::vector<Detection> merged_edge_objects = mergeEdgeObjects(all_detections);
    
    // 3. 应用非极大值抑制
    std::vector<Detection> final_detections = nonMaximumSuppression(
        merged_edge_objects, large_object_classes, class_names);
    
    return final_detections;
}

void ResultMerger::setMergeParams(float iou_threshold, bool filter_edge,
                                int edge_threshold, int min_area) {
    iou_threshold_ = iou_threshold;
    filter_edge_ = filter_edge;
    edge_threshold_ = edge_threshold;
    min_area_ = min_area;
}

std::vector<Detection> ResultMerger::edgeFilter(
    const std::vector<Detection>& detections,
    const SliceInfo& slice_info) {
    
    std::vector<Detection> filtered_detections;
    
    for (const auto& detection : detections) {
        // 计算边界框的面积
        int area = detection.box.width * detection.box.height;
        
        // 检查边界框是否小于过滤面积
        if (area < min_area_) {
            continue; // 如果是，则跳过此检测
        }
        
        // 检查边界框是否在边缘阈值之内
        bool is_on_edge = detection.box.x < edge_threshold_ || 
                          detection.box.y < edge_threshold_ ||
                          detection.box.x + detection.box.width > slice_info.slice.cols - edge_threshold_ ||
                          detection.box.y + detection.box.height > slice_info.slice.rows - edge_threshold_;
        
        if (!is_on_edge || !filter_edge_) {
            // 调整检测框坐标到原始图像坐标系
            Detection adjusted_detection = detection;
            adjusted_detection.box.x += slice_info.x_offset;
            adjusted_detection.box.y += slice_info.y_offset;
            
            // 调整分割点坐标
            for (auto& point : adjusted_detection.segmentationPoints) {
                point.x += slice_info.x_offset;
                point.y += slice_info.y_offset;
            }
            
            // 记录切片信息
            adjusted_detection.offset = {slice_info.x_offset, slice_info.y_offset};
            
            filtered_detections.push_back(adjusted_detection);
        }
        else if (detection.box.width > 100 || detection.box.height > 100) {
            // 大目标即使在边缘也保留，但标记为边缘大目标
            Detection adjusted_detection = detection;
            adjusted_detection.box.x += slice_info.x_offset;
            adjusted_detection.box.y += slice_info.y_offset;
            
            for (auto& point : adjusted_detection.segmentationPoints) {
                point.x += slice_info.x_offset;
                point.y += slice_info.y_offset;
            }
            
            adjusted_detection.edge_oversize = true;
            adjusted_detection.offset = {slice_info.x_offset, slice_info.y_offset};
            
            filtered_detections.push_back(adjusted_detection);
        }
    }
    
    return filtered_detections;
}

// 计算两个边界框的IOU
float calculateIOU(const cv::Rect& a, const cv::Rect& b) {
    float cross_left = std::max(a.x, b.x);
    float cross_top = std::max(a.y, b.y);
    float cross_right = std::min(a.x + a.width, b.x + b.width);
    float cross_bottom = std::min(a.y + a.height, b.y + b.height);

    float cross_area = std::max(0.0f, cross_right - cross_left) * 
                       std::max(0.0f, cross_bottom - cross_top);
    float union_area = (a.width * a.height) + (b.width * b.height) - cross_area;
    
    return (cross_area == 0 || union_area == 0) ? 0.0f : cross_area / union_area;
}

std::vector<Detection> ResultMerger::nonMaximumSuppression(
    const std::vector<Detection>& detections,
    const std::unordered_set<std::string>& large_object_classes,
    const std::vector<std::string>& class_names) {
    
    // 创建一个类别的索引映射，方便快速查找类别在 classes 中的位置
    std::unordered_map<std::string, int> class_index_map;
    for (size_t i = 0; i < class_names.size(); ++i) {
        class_index_map[class_names[i]] = static_cast<int>(i);
    }
    
    // 复制检测结果用于排序和处理
    std::vector<Detection> output = detections;
    
    // 按置信度排序，如果置信度相同，则按类别在 classes 中的顺序排序
    std::sort(output.begin(), output.end(), 
              [&class_index_map](const Detection& a, const Detection& b) {
                  if (a.confidence == b.confidence) {
                      // 如果置信度相同，按类别索引排序
                      return class_index_map.at(a.className) < class_index_map.at(b.className);
                  }
                  // 否则按置信度降序排序
                  return a.confidence > b.confidence;
              });
    
    std::vector<bool> remove_flags(output.size(), false);
    std::mutex mtx; // 互斥锁，用于多线程处理
    
    // 定义NMS处理函数
    auto process_nms = [&](const std::vector<size_t>& indices) {
        for (size_t idx : indices) {
            if (remove_flags[idx])
                continue;

            const auto& ibox = output[idx];

            for (size_t j = idx + 1; j < output.size(); ++j) {
                if (remove_flags[j] || ibox.confidence < output[j].confidence)
                    continue;

                const auto& jbox = output[j];
                if (calculateIOU(ibox.box, jbox.box) >= iou_threshold_) {
                    std::lock_guard<std::mutex> lock(mtx);
                    remove_flags[j] = true;
                }
            }
        }
    };
    
    // 处理大目标类别
    for (size_t i = 0; i < output.size(); ++i) {
        const auto& ibox = output[i];
        if (large_object_classes.find(ibox.className) != large_object_classes.end()) {
            for (size_t j = 0; j < output.size(); ++j) {
                if (i == j)
                    continue;

                const auto& jbox = output[j];
                if (large_object_classes.find(jbox.className) == large_object_classes.end() &&
                    (jbox.box.x >= ibox.box.x - 2 && 
                     jbox.box.x + jbox.box.width <= ibox.box.x + ibox.box.width + 2 &&
                     jbox.box.y >= ibox.box.y - 2 && 
                     jbox.box.y + jbox.box.height <= ibox.box.y + ibox.box.height + 2)) {
                    std::lock_guard<std::mutex> lock(mtx);
                    remove_flags[j] = true;
                }
            }
        }
    }
    
    // 多线程处理NMS
    const int num_threads = 4;
    std::vector<std::thread> threads;
    std::vector<std::vector<size_t>> thread_indices(num_threads);

    // 使用索引分配给每个线程
    for (size_t i = 0; i < output.size(); ++i) {
        thread_indices[i / 10 % num_threads].push_back(i);
    }

    // 启动线程处理
    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back(process_nms, thread_indices[i]);
    }

    for (auto& t : threads) {
        t.join(); // 等待所有线程完成
    }
    
    // 收集未被移除的检测结果
    std::vector<Detection> final_result;
    for (size_t i = 0; i < output.size(); ++i) {
        if (!remove_flags[i]) {
            final_result.push_back(output[i]);
        }
    }
    
    return final_result;
}

// DFS搜索连通区域
void dfs(int box_idx, const std::vector<cv::Rect>& boxes, 
        std::vector<bool>& visited, std::set<int>& merged_indices, 
        float iou_thres = 0.05) {
    std::vector<int> stack = {box_idx};

    while (!stack.empty()) {
        int idx = stack.back();
        stack.pop_back();
        
        if (!visited[idx]) {
            visited[idx] = true;
            merged_indices.insert(idx);

            for (size_t neighbor_idx = 0; neighbor_idx < boxes.size(); ++neighbor_idx) {
                if (!visited[neighbor_idx] && 
                    calculateIOU(boxes[idx], boxes[neighbor_idx]) > iou_thres) {
                    stack.push_back(neighbor_idx);
                }
            }
        }
    }
}

std::vector<Detection> ResultMerger::mergeEdgeObjects(
    const std::vector<Detection>& detections) {
    
    // 分离边缘大目标和普通目标
    std::vector<Detection> oversize_objects;
    std::vector<Detection> normal_objects;
    
    for (const auto& detection : detections) {
        if (detection.edge_oversize) {
            oversize_objects.push_back(detection);
        } else {
            normal_objects.push_back(detection);
        }
    }
    
    // 如果没有边缘大目标，直接返回原始检测结果
    if (oversize_objects.empty()) {
        return detections;
    }
    
    // 合并边缘大目标
    std::vector<Detection> merged_detections;
    std::vector<bool> visited(oversize_objects.size(), false);
    std::vector<cv::Rect> boxes(oversize_objects.size());

    for (size_t i = 0; i < oversize_objects.size(); ++i) {
        boxes[i] = oversize_objects[i].box;
    }

    for (size_t i = 0; i < oversize_objects.size(); ++i) {
        if (!visited[i]) {
            std::set<int> merged_indices;
            dfs(i, boxes, visited, merged_indices, 0.05f);

            if (merged_indices.size() > 1) {
                // 合并多个边缘大目标
                cv::Rect merged_box = boxes[*merged_indices.begin()];
                std::vector<cv::Point> all_segmentationPoints;

                bool has_valid_segmentation = false;

                for (int idx : merged_indices) {
                    merged_box |= boxes[idx];
                    all_segmentationPoints.insert(all_segmentationPoints.end(),
                                              oversize_objects[idx].segmentationPoints.begin(),
                                              oversize_objects[idx].segmentationPoints.end());

                    if (!oversize_objects[idx].segmentationPoints.empty()) {
                        has_valid_segmentation = true;
                    }
                }

                if (!has_valid_segmentation) {
                    // 如果没有有效的分割点，直接创建一个合并的检测框
                    Detection merged_detection = oversize_objects[*merged_indices.begin()];
                    merged_detection.box = merged_box;

                    float max_confidence = 0;
                    for (int idx : merged_indices) {
                        max_confidence = std::max(max_confidence, oversize_objects[idx].confidence);
                    }
                    merged_detection.confidence = max_confidence;

                    merged_detections.push_back(merged_detection);
                    continue;
                }

                // 创建与 merged_box 大小相同的空白图像
                cv::Mat mask = cv::Mat::zeros(merged_box.height, merged_box.width, CV_8UC1);

                // 在空白图像上绘制填充轮廓
                for (int idx : merged_indices) {
                    std::vector<cv::Point> shifted_points;
                    for (const auto& point : oversize_objects[idx].segmentationPoints) {
                        shifted_points.emplace_back(point.x - merged_box.x, point.y - merged_box.y);
                    }
                    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{shifted_points}, cv::Scalar(255));
                }

                // 找到外围轮廓
                std::vector<std::vector<cv::Point>> contours;
                cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

                // 创建合并的检测结果
                if (!contours.empty()) {
                    Detection merged_detection = oversize_objects[*merged_indices.begin()];
                    merged_detection.box = merged_box;

                    float max_confidence = 0;
                    for (int idx : merged_indices) {
                        max_confidence = std::max(max_confidence, oversize_objects[idx].confidence);
                    }
                    merged_detection.confidence = max_confidence;

                    std::vector<cv::Point> outer_contour;
                    for (const auto& pt : contours[0]) {
                        outer_contour.emplace_back(pt.x + merged_box.x, pt.y + merged_box.y);
                    }
                    merged_detection.segmentationPoints = outer_contour;

                    merged_detections.push_back(merged_detection);
                }
            } else {
                // 单个边缘大目标，直接添加
                merged_detections.push_back(oversize_objects[*merged_indices.begin()]);
            }
        }
    }

    // 合并所有结果
    normal_objects.insert(normal_objects.end(), merged_detections.begin(), merged_detections.end());
    return normal_objects;
}

} // namespace oversize
