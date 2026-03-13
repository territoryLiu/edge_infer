// 继承自InferBase，实现InferBase的接口

#ifndef RKNN_ENGINE_H
#define RKNN_ENGINE_H

#include <vector>
#include <rknn_api.h>

#include "compatibility/unified_status.h"
#include "compatibility/unified_result.h"
#include "compatibility/unified_type.h"
#include "compatibility/unified_config.h"
#include "inference/engine.h"

class RKEngine : public InferenceEngine
{
public:
    RKEngine() : rknn_ctx_(0), ctx_created_(false), input_num_(0), output_num_(0){}; // 构造函数，初始化
    ~RKEngine() override;                                                            // 析构函数

    UnifiedStatus LoadModelFile(const char *model_file) override;                                                        // 加载模型文件
    const std::vector<tensor_attr_s> &GetInputShapes() override;                                                       // 获取输入张量的形状
    const std::vector<tensor_attr_s> &GetOutputShapes() override;                                                      // 获取输出张量的形状
    UnifiedStatus Run(std::vector<tensor_data_s> &inputs, std::vector<tensor_data_s> &outputs, bool want_float) override; // 运行模型
    edge_infer::BackendType getBackendType() const override;                                                           // 获取后端类型
    bool isInitialized() const override;                                                                               // 检查是否已初始化

private:
    // rknn context
    rknn_context rknn_ctx_; // rknn context
    bool ctx_created_;      // rknn context是否创建

    uint32_t input_num_;  // 输入的数量
    uint32_t output_num_; // 输出的数量

    std::vector<tensor_attr_s> in_shapes_;  // 输入张量的形状
    std::vector<tensor_attr_s> out_shapes_; // 输出张量的形状
};

#endif // RKNN_ENGINE_H
