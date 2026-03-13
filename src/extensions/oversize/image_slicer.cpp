#include "image_slicer.h"
#include <cmath>

namespace oversize {

ImageSlicer::ImageSlicer(int slice_width, int slice_height, 
                         int overlap_x, int overlap_y)
    : slice_width_(slice_width), slice_height_(slice_height),
      overlap_x_(overlap_x), overlap_y_(overlap_y) {}

std::vector<SliceInfo> ImageSlicer::slice(const cv::Mat& image) {
    std::vector<SliceInfo> slices;
    
    // 计算行列数
    int rows = std::ceil(static_cast<double>(image.rows - overlap_y_) / 
                         (slice_height_ - overlap_y_));
    int cols = std::ceil(static_cast<double>(image.cols - overlap_x_) / 
                         (slice_width_ - overlap_x_));
    
    int slice_id = 0;
    
    for (int r = 0; r < rows; ++r) {
        // 计算当前行的高度范围
        int y_max = std::min((r * (slice_height_ - overlap_y_)) + slice_height_, 
                             image.rows);
        int y_min = y_max - slice_height_;
        
        for (int c = 0; c < cols; ++c) {
            // 计算当前列的宽度范围
            int x_max = std::min((c * (slice_width_ - overlap_x_)) + slice_width_, 
                                image.cols);
            int x_min = x_max - slice_width_;
            
            // 提取切片
            cv::Mat slice = image(cv::Range(y_min, y_max), cv::Range(x_min, x_max));
            
            // 创建切片信息
            SliceInfo info;
            info.slice = slice.clone();
            info.slice_id = slice_id++;
            info.x_offset = x_min;
            info.y_offset = y_min;
            info.original_width = image.cols;
            info.original_height = image.rows;
            info.row_index = r;
            info.col_index = c;
            
            slices.push_back(info);
        }
    }
    
    return slices;
}

int ImageSlicer::getSliceCount(int image_width, int image_height) const {
    int rows = std::ceil(static_cast<double>(image_height - overlap_y_) / 
                         (slice_height_ - overlap_y_));
    int cols = std::ceil(static_cast<double>(image_width - overlap_x_) / 
                         (slice_width_ - overlap_x_));
    
    return rows * cols;
}

void ImageSlicer::setSliceParams(int slice_width, int slice_height, 
                                int overlap_x, int overlap_y) {
    slice_width_ = slice_width;
    slice_height_ = slice_height;
    overlap_x_ = overlap_x;
    overlap_y_ = overlap_y;
}

} // namespace oversize
