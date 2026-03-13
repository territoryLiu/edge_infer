# TensorRT Backend CMakeLists.txt

# 直接设置路径（基于用户提供的环境配置）
set(CUDA_HOME "/usr/local/cuda-11.8")
set(TENSORRT_HOME "/usr")

# 设置 TensorRT 路径
set(TENSORRT_INCLUDE_DIR "${TENSORRT_HOME}/include/x86_64-linux-gnu")
set(TENSORRT_LIB_DIR "${TENSORRT_HOME}/lib/x86_64-linux-gnu")
set(TENSORRT_LIBRARY "${TENSORRT_LIB_DIR}/libnvinfer.so")
set(TENSORRT_PLUGIN_LIBRARY "${TENSORRT_LIB_DIR}/libnvinfer_plugin.so")

# 设置 CUDA 路径
set(CUDA_INCLUDE_DIR "${CUDA_HOME}/targets/x86_64-linux/include")
set(CUDA_LIB_DIR "${CUDA_HOME}/targets/x86_64-linux/lib")
set(CUDA_LIBRARIES 
    "${CUDA_LIB_DIR}/libcudart.so"
    "${CUDA_LIB_DIR}/libcublas.so"
    "${CUDA_LIB_DIR}/libcurand.so"
)

# 验证路径
if(NOT EXISTS "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
    message(FATAL_ERROR "TensorRT header not found: ${TENSORRT_INCLUDE_DIR}/NvInfer.h")
endif()

if(NOT EXISTS "${TENSORRT_LIBRARY}")
    message(FATAL_ERROR "TensorRT library not found: ${TENSORRT_LIBRARY}")
endif()

if(NOT EXISTS "${CUDA_INCLUDE_DIR}/cuda_runtime.h")
    message(FATAL_ERROR "CUDA header not found: ${CUDA_INCLUDE_DIR}/cuda_runtime.h")
endif()

message(STATUS "Found TensorRT: ${TENSORRT_LIBRARY}")
message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "CUDA include: ${CUDA_INCLUDE_DIR}")
message(STATUS "CUDA libraries: ${CUDA_LIBRARIES}")
message(STATUS "Using CUDA processing: ${USE_CUDA_PROCESS}")

# Enable CUDA language
enable_language(CUDA)

# Add subdirectories
add_subdirectory(engine)
add_subdirectory(process)
add_subdirectory(task)

# Get sources from subdirectories
get_property(ENGINE_SOURCES GLOBAL PROPERTY TENSORRT_ENGINE_SOURCES)
get_property(PROCESS_SOURCES GLOBAL PROPERTY TENSORRT_PROCESS_SOURCES)
get_property(TASK_SOURCES GLOBAL PROPERTY TENSORRT_TASK_SOURCES)

# Create static library for TensorRT backend
add_library(tensorrt_backend STATIC
    ${ENGINE_SOURCES}
    ${PROCESS_SOURCES}
    ${TASK_SOURCES}
)

# Set CUDA properties
set_property(TARGET tensorrt_backend PROPERTY CUDA_STANDARD 17)
set_property(TARGET tensorrt_backend PROPERTY CUDA_STANDARD_REQUIRED ON)

# Include directories
target_include_directories(tensorrt_backend PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TENSORRT_INCLUDE_DIR}
    ${CUDA_INCLUDE_DIR}
    /usr/include/x86_64-linux-gnu
    ${CMAKE_SOURCE_DIR}/src/inference
)

# Link libraries
target_link_libraries(tensorrt_backend PRIVATE
    ${TENSORRT_LIBRARY}
    ${TENSORRT_PLUGIN_LIBRARY}
    ${CUDA_LIBRARIES}
)

# Compile definitions
target_compile_definitions(tensorrt_backend PRIVATE
    -DUSE_TENSORRT
)

# 如果启用CUDA处理，添加相应的编译定义
if(USE_CUDA_PROCESS)
    target_compile_definitions(tensorrt_backend PRIVATE -DUSE_CUDA_PROCESS)
endif()

# Set global property for parent CMakeLists.txt
set_property(GLOBAL PROPERTY TENSORRT_OBJECTS tensorrt_backend)

# CUDA compilation flags
set_property(TARGET tensorrt_backend PROPERTY CUDA_FLAGS "-O3 -lineinfo")

# 设置 CUDA 架构（根据你的 GPU 调整）
set_property(TARGET tensorrt_backend PROPERTY CUDA_ARCHITECTURES "75;80;86")

# 设置 CUDA 分离编译
set_property(TARGET tensorrt_backend PROPERTY CUDA_SEPARABLE_COMPILATION ON)