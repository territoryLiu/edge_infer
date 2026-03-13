#ifndef UNIFIED_STATUS_H
#define UNIFIED_STATUS_H

#include <string>
#include <exception>

namespace edge_infer {

/**
 * @brief 统一状态码枚举
 * 
 * 定义了统一动态库中可能出现的各种状态和错误码
 */
enum class UnifiedStatus {
    SUCCESS = 0,                    ///< 成功
    BACKEND_NOT_AVAILABLE,          ///< 后端不可用
    MODEL_LOAD_FAILED,              ///< 模型加载失败
    INFERENCE_FAILED,               ///< 推理失败
    INVALID_CONFIG,                 ///< 无效配置
    MEMORY_ERROR,                   ///< 内存错误
    INITIALIZATION_FAILED,          ///< 初始化失败
    INVALID_INPUT,                  ///< 无效输入
    INVALID_OUTPUT,                 ///< 无效输出
    RESOURCE_CLEANUP_FAILED,        ///< 资源清理失败
    BACKEND_SWITCH_FAILED,          ///< 后端切换失败
    OVERSIZE_PROCESSING_FAILED,     ///< 大尺寸图像处理失败
    MODEL_INVALID,                  ///< 模型无效
    ENGINE_NOT_INITIALIZED,         ///< 引擎未初始化
    CONTEXT_INIT_FAILED,            ///< 上下文初始化失败
    DEVICE_ERROR,                   ///< 设备错误
    INPUT_DATA_MISMATCH,            ///< 输入数据不匹配
    OUTPUT_DATA_MISMATCH,           ///< 输出数据不匹配
    RUNTIME_ERROR,                  ///< 运行时错误
    UNKNOWN_ERROR                   ///< 未知错误
};

/**
 * @brief 后端类型枚举
 */
enum class BackendType {
    AUTO,       ///< 自动选择
    RKNN,       ///< RKNN后端
    ASCEND,     ///< Ascend后端
    TENSORRT    ///< TensorRT后端
};

// TaskType is defined in compatibility/infer.h
// We use the existing TaskType enum to maintain compatibility

/**
 * @brief 统一异常类
 * 
 * 提供统一的异常处理机制，包含状态码和详细错误信息
 */
class UnifiedException : public std::exception {
public:
    /**
     * @brief 构造函数
     * @param status 错误状态码
     * @param message 错误消息
     */
    UnifiedException(UnifiedStatus status, const std::string& message);
    
    /**
     * @brief 获取异常描述
     * @return 异常描述字符串
     */
    const char* what() const noexcept override;
    
    /**
     * @brief 获取状态码
     * @return 统一状态码
     */
    UnifiedStatus getStatus() const { return status_; }
    
    /**
     * @brief 获取详细错误消息
     * @return 错误消息字符串
     */
    const std::string& getMessage() const { return message_; }

private:
    UnifiedStatus status_;      ///< 错误状态码
    std::string message_;       ///< 错误消息
    std::string full_message_;  ///< 完整错误消息（包含状态码）
};

/**
 * @brief 将统一状态码转换为字符串描述
 * @param status 统一状态码
 * @return 状态描述字符串
 */
const char* getUnifiedStatusString(UnifiedStatus status);

/**
 * @brief 将后端类型转换为字符串描述
 * @param backend 后端类型
 * @return 后端类型字符串
 */
const char* getBackendTypeString(BackendType backend);



} // namespace edge_infer

#endif // UNIFIED_STATUS_H
