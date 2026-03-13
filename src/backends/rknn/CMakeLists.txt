# RKNN框架的CMakeLists.txt

# RKNN处理选项
option(USE_RAG_PROCESS "Use RAG for preprocessing" OFF)

# 设置RKNN相关路径和库
set(LIB_ARCH "aarch64")
set(DEVICE_NAME "RK3588")
set(RKNN_API_PATH ${CMAKE_CURRENT_SOURCE_DIR}/librknn_api)
set(RKNN_API_INCLUDE_PATH /home/orangepi/rknpu2/runtime/Linux/librknn_api/include)
set(RKNN_API_LIB_PATH /home/orangepi/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so)

# 添加RKNN相关头文件目录
include_directories(
    ${RKNN_API_INCLUDE_PATH}
)

# 编译RKNN引擎库
add_library(rknn_engine OBJECT
    engine/rknn_engine.cpp
)

# 编译RKNN处理库
add_library(rknn_process OBJECT
    process/rag_preprocess.cpp
)

# 编译RKNN任务库
add_library(rknn_task OBJECT
    task/base.cpp
    task/detect.cpp
    task/segment.cpp
)

# 导出对象给主CMakeLists.txt
set(RKNN_OBJECTS $<TARGET_OBJECTS:rknn_engine> $<TARGET_OBJECTS:rknn_process> $<TARGET_OBJECTS:rknn_task> PARENT_SCOPE)

message(STATUS "RKNN configuration completed.")