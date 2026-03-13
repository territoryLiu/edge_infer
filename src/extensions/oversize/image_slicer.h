#ifndef IMAGE_SLICER_H
#define IMAGE_SLICER_H

#include <vector>
#include <opencv2/opencv.hpp>

namespace oversize {

struct SliceInfo {
    cv::Mat slice;           // 切片图像
    int slice_id;            // 切片ID
    int x_offset;            // X轴偏移
    int y_offset;            // Y轴偏移
    int original_width;      // 原始宽度
    int original_height;     // 原始高度
    int row_index;           // 行索引
    int col_index;           // 列索引
};

class ImageSlicer {
public:
    /**
     * @brief 构造函数
     * @param slice_width 切片宽度
     * @param slice_height 切片高度
     * @param overlap_x X轴重叠像素
     * @param overlap_y Y轴重叠像素
     */
    ImageSlicer(int slice_width = 640, int slice_height = 640, 
                int overlap_x = 100, int overlap_y = 100);

    /**
     * @brief 切割图像
     * @param image 输入图像
     * @return 切片信息列表
     */
    std::vector<SliceInfo> slice(const cv::Mat& image);

    /**
     * @brief 获取切片总数
     * @param image_width 图像宽度
     * @param image_height 图像高度
     * @return 切片总数
     */
    int getSliceCount(int image_width, int image_height) const;

    /**
     * @brief 设置切片参数
     * @param slice_width 切片宽度
     * @param slice_height 切片高度
     * @param overlap_x X轴重叠像素
     * @param overlap_y Y轴重叠像素
     */
    void setSliceParams(int slice_width, int slice_height, 
                        int overlap_x, int overlap_y);

private:
    int slice_width_;   // 切片宽度
    int slice_height_;  // 切片高度
    int overlap_x_;     // X轴重叠像素
    int overlap_y_;     // Y轴重叠像素
};

} // namespace oversize

#endif // IMAGE_SLICER_H