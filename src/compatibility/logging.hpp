#ifndef LOGGING_HPP
#define LOGGING_HPP

#include <cstdio>
#include <cstdint> // 提供 int32_t 定义
#include <cstdlib> // 提供 exit
#include <mutex>   // 提供线程安全支持

// 日志级别定义
enum LogLevel
{
    LOG_LEVEL_NONE = 0,    // 无日志
    LOG_LEVEL_ERROR = 1,   // 错误
    LOG_LEVEL_WARNING = 2, // 警告
    LOG_LEVEL_INFO = 3,    // 信息
    LOG_LEVEL_DEBUG = 4    // 调试
};

// 全局日志级别
inline int32_t g_log_level = LOG_LEVEL_INFO;

// 全局日志文件指针
inline FILE *g_log_file = nullptr;

// 线程安全的互斥锁
inline std::mutex g_log_mutex;

// 初始化日志系统
inline void init_logging(const char *log_file_path)
{
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_file = fopen(log_file_path, "a");
    if (g_log_file == nullptr)
    {
        fprintf(stderr, "Failed to open log file: %s\n", log_file_path);
        exit(EXIT_FAILURE);
    }
}

// 关闭日志系统
inline void close_logging()
{
    std::lock_guard<std::mutex> lock(g_log_mutex);
    if (g_log_file != nullptr)
    {
        fclose(g_log_file);
        g_log_file = nullptr;
    }
}

// 日志宏定义
#define NN_LOG_ERROR(...)                                  \
    do                                                     \
    {                                                      \
        if (g_log_level >= LOG_LEVEL_ERROR)                \
        {                                                  \
            std::lock_guard<std::mutex> lock(g_log_mutex); \
            if (g_log_file != nullptr)                     \
            {                                              \
                fprintf(g_log_file, "[NN_ERROR] ");        \
                fprintf(g_log_file, __VA_ARGS__);          \
                fprintf(g_log_file, "\n");                 \
                fflush(g_log_file);                        \
            }                                              \
            printf("[NN_ERROR] ");                         \
            printf(__VA_ARGS__);                           \
            printf("\n");                                  \
        }                                                  \
    } while (0)

#define NN_LOG_WARNING(...)                                \
    do                                                     \
    {                                                      \
        if (g_log_level >= LOG_LEVEL_WARNING)              \
        {                                                  \
            std::lock_guard<std::mutex> lock(g_log_mutex); \
            if (g_log_file != nullptr)                     \
            {                                              \
                fprintf(g_log_file, "[NN_WARNING] ");      \
                fprintf(g_log_file, __VA_ARGS__);          \
                fprintf(g_log_file, "\n");                 \
                fflush(g_log_file);                        \
            }                                              \
            printf("[NN_WARNING] ");                       \
            printf(__VA_ARGS__);                           \
            printf("\n");                                  \
        }                                                  \
    } while (0)

#define NN_LOG_INFO(...)                                   \
    do                                                     \
    {                                                      \
        if (g_log_level >= LOG_LEVEL_INFO)                 \
        {                                                  \
            std::lock_guard<std::mutex> lock(g_log_mutex); \
            if (g_log_file != nullptr)                     \
            {                                              \
                fprintf(g_log_file, "[NN_INFO] ");         \
                fprintf(g_log_file, __VA_ARGS__);          \
                fprintf(g_log_file, "\n");                 \
                fflush(g_log_file);                        \
            }                                              \
            printf("[NN_INFO] ");                          \
            printf(__VA_ARGS__);                           \
            printf("\n");                                  \
        }                                                  \
    } while (0)

#define NN_LOG_DEBUG(...)                                  \
    do                                                     \
    {                                                      \
        if (g_log_level >= LOG_LEVEL_DEBUG)                \
        {                                                  \
            std::lock_guard<std::mutex> lock(g_log_mutex); \
            if (g_log_file != nullptr)                     \
            {                                              \
                fprintf(g_log_file, "[NN_DEBUG] ");        \
                fprintf(g_log_file, __VA_ARGS__);          \
                fprintf(g_log_file, "\n");                 \
                fflush(g_log_file);                        \
            }                                              \
            printf("[NN_DEBUG] ");                         \
            printf(__VA_ARGS__);                           \
            printf("\n");                                  \
        }                                                  \
    } while (0)

#endif // LOGGING_HPP