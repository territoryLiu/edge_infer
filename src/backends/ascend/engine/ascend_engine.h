#ifndef ASCEND_ENGINE_H
#define ASCEND_ENGINE_H

#include "AclLiteResource.h"
#include "AclLiteModel.h"
#include <vector>
#include <memory>
#include "inference/engine.h"
#include "backends/ascend/engine/acl_resource.hpp"
#include "compatibility/unified_status.h"
#include "compatibility/unified_type.h"

class AscendEngine : public InferenceEngine
{
public:
    AscendEngine();
    ~AscendEngine() override;

    UnifiedStatus LoadModelFile(const char *model_file) override;
    UnifiedStatus Run(std::vector<tensor_data_s> &inputs, std::vector<tensor_data_s> &outputs, bool want_float) override;
    const std::vector<tensor_attr_s> &GetInputShapes() override;
    const std::vector<tensor_attr_s> &GetOutputShapes() override;
    
    edge_infer::BackendType getBackendType() const override;
    bool isInitialized() const override;

private:
    /**
     * @brief 初始化模型输入输出形状信息
     * @return true表示成功，false表示失败
     */
    bool initializeModelShapes();

    AclLiteModel model_;
    aclrtContext context_;
    int32_t deviceId_; // 记录使用的设备ID
    bool initialized_;
    std::vector<tensor_attr_s> input_shapes_;  // 输入张量的形状
    std::vector<tensor_attr_s> output_shapes_; // 输出张量的形状
};

std::shared_ptr<InferBase> CreateAscendEngine();

#endif // ASCEND_ENGINE_H