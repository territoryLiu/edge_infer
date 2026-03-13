cmake_minimum_required(VERSION 3.11 FATAL_ERROR)
project(edge_infer VERSION 0.0.1 LANGUAGES CXX)

# 构建类型
set(CMAKE_BUILD_TYPE Debug)
# set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

message(STATUS "System: ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_VERSION}")

# ------------------------------
# 推理框架选项
# ------------------------------
option(USE_ASCEND "Use Ascend NPU" OFF)
option(USE_RKNN "Use RKNN NPU" ON)
option(USE_TENSORRT "Use TensorRT GPU" OFF)
option(USE_CUDA_PROCESS "Use CUDA for preprocessing and postprocessing" OFF)

if(NOT USE_ASCEND AND NOT USE_RKNN AND NOT USE_TENSORRT)
    message(FATAL_ERROR "At least one inference backend must be enabled: USE_ASCEND, USE_RKNN, or USE_TENSORRT")
endif()

# ------------------------------
# 查找 OpenCV
# ------------------------------
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV include path: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

# ------------------------------
# Ascend 路径配置
# ------------------------------
if(USE_ASCEND)
    # 使用环境变量或默认路径
    set(ASCEND_DDK_PATH $ENV{DDK_PATH})
    if(NOT ASCEND_DDK_PATH)
        set(ASCEND_DDK_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "Ascend DDK Path")
        message(STATUS "DDK_PATH not set, using default: ${ASCEND_DDK_PATH}")
    endif()

    set(ASCEND_LIB_PATH $ENV{NPU_HOST_LIB})
    if(NOT ASCEND_LIB_PATH)
        set(ASCEND_LIB_PATH "/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64/stub" CACHE PATH "Ascend Lib Path")
        message(STATUS "NPU_HOST_LIB not set, using default: ${ASCEND_LIB_PATH}")
    endif()

    # 验证关键头文件
    if(NOT EXISTS "${ASCEND_DDK_PATH}/runtime/include/acl/acl.h")
        message(FATAL_ERROR "ACL header not found: ${ASCEND_DDK_PATH}/runtime/include/acl/acl.h")
    endif()

    if(NOT EXISTS "/usr/local/Ascend/thirdpart/include/AclLiteResource.h")
        message(FATAL_ERROR "AclLiteResource.h not found! Please check thirdpart installation.")
    endif()
endif()

# ------------------------------
# RKNN 路径配置
# ------------------------------
if(USE_RKNN)
    set(LIB_ARCH "aarch64")
    set(DEVICE_NAME "RK3588")
    # 可以从环境变量读取，或硬编码（建议用户可配置）
    set(RKNN_API_INCLUDE_PATH $ENV{RKNN_API_INCLUDE_PATH} CACHE PATH "RKNN API include path")
    set(RKNN_API_LIB_PATH $ENV{RKNN_API_LIB_PATH} CACHE FILEPATH "RKNN runtime library path")

    if(NOT RKNN_API_INCLUDE_PATH)
        set(RKNN_API_INCLUDE_PATH "/home/orangepi/rknpu2/runtime/Linux/librknn_api/include" CACHE PATH "Default RKNN include path" FORCE)
    endif()

    if(NOT RKNN_API_LIB_PATH)
        set(RKNN_API_LIB_PATH "/home/orangepi/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so" CACHE FILEPATH "Default RKNN lib path" FORCE)
    endif()

    if(NOT EXISTS "${RKNN_API_INCLUDE_PATH}/rknn_api.h")
        message(FATAL_ERROR "rknn_api.h not found at: ${RKNN_API_INCLUDE_PATH}")
    endif()

    if(NOT EXISTS "${RKNN_API_LIB_PATH}")
        message(FATAL_ERROR "librknnrt.so not found at: ${RKNN_API_LIB_PATH}")
    endif()
endif()

# ------------------------------
# TensorRT 路径配置
# ------------------------------
if(USE_TENSORRT)
    # 直接设置路径（基于用户提供的环境配置）
    set(CUDA_HOME "/usr/local/cuda-11.8")
    set(TENSORRT_HOME "/usr")

    # 设置 CUDA 路径
    set(CMAKE_CUDA_COMPILER "${CUDA_HOME}/bin/nvcc")
    set(CUDA_TOOLKIT_ROOT_DIR "${CUDA_HOME}")
    
    # 验证关键文件存在
    if(NOT EXISTS "${CUDA_HOME}/bin/nvcc")
        message(FATAL_ERROR "CUDA compiler not found: ${CUDA_HOME}/bin/nvcc")
    endif()
    
    if(NOT EXISTS "${TENSORRT_HOME}/include/x86_64-linux-gnu/NvInfer.h")
        message(FATAL_ERROR "TensorRT header not found: ${TENSORRT_HOME}/include/x86_64-linux-gnu/NvInfer.h")
    endif()
    
    if(NOT EXISTS "${TENSORRT_HOME}/lib/x86_64-linux-gnu/libnvinfer.so")
        message(FATAL_ERROR "TensorRT library not found: ${TENSORRT_HOME}/lib/x86_64-linux-gnu/libnvinfer.so")
    endif()
    
    message(STATUS "Using CUDA: ${CUDA_HOME}")
    message(STATUS "Using TensorRT: ${TENSORRT_HOME}")
endif()

# ------------------------------
# 全局包含路径
# ------------------------------
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)

if(USE_ASCEND)
    include_directories(
        ${ASCEND_DDK_PATH}/runtime/include
        /usr/local/Ascend/thirdpart/include
    )
endif()

if(USE_RKNN)
    include_directories(
        ${RKNN_API_INCLUDE_PATH}
    )
endif()

if(USE_TENSORRT)
    include_directories(
        ${CUDA_HOME}/targets/x86_64-linux/include
        ${TENSORRT_HOME}/include
        ${TENSORRT_HOME}/include/x86_64-linux-gnu
    )
endif()

# ------------------------------
# 全局动态库：edge_infer_unified
# ------------------------------

# 添加各层的子目录
# add_subdirectory(src/engine)  # src/engine目录不存在，注释掉
add_subdirectory(src/inference)
add_subdirectory(src/compatibility)
add_subdirectory(src/extensions)

# 统一库源文件列表（使用对象库）
set(UNIFIED_OBJECTS
    # ${CORE_OBJECTS}  # src/engine目录不存在，注释掉
    # ${ENGINE_OBJECTS}  # src/engine目录不存在，注释掉
    ${INFERENCE_OBJECTS}
    ${COMPATIBILITY_OBJECTS}
    ${EXTENSIONS_OBJECTS}
)

# 条件编译：添加后端特定的源文件
if(USE_ASCEND)
    message(STATUS "Building unified library with Ascend NPU support")
    add_compile_definitions(ENABLE_DVPP_INTERFACE)
    add_subdirectory(src/backends/ascend)
    list(APPEND UNIFIED_BACKEND_SOURCES ${ASCEND_OBJECTS})
endif()

if(USE_RKNN)
    message(STATUS "Building unified library with RKNN NPU support")
    add_subdirectory(src/backends/rknn)
    list(APPEND UNIFIED_BACKEND_SOURCES ${RKNN_OBJECTS})
endif()

if(USE_TENSORRT)
    message(STATUS "Building unified library with TensorRT GPU support")
    enable_language(CUDA)
    add_subdirectory(src/backends/tensorrt)
    # 不需要在这里添加 tensorrt_backend，它会在链接时处理
endif()

# 创建统一动态库
add_library(edge_infer_unified SHARED
    ${UNIFIED_OBJECTS}
    ${UNIFIED_BACKEND_SOURCES}
)

# 设置统一库的链接库
target_link_libraries(edge_infer_unified 
    ${OpenCV_LIBS}
)

# 条件链接后端特定的库
if(USE_ASCEND)
    target_link_libraries(edge_infer_unified
        "${ASCEND_LIB_PATH}/libascendcl.so"
        "${ASCEND_LIB_PATH}/libacl_dvpp.so"
        /usr/local/Ascend/thirdpart/lib/libacllite.so
        stdc++ dl rt
    )
endif()

if(USE_RKNN)
    target_link_libraries(edge_infer_unified
        ${RKNN_API_LIB_PATH}
    )
endif()

if(USE_TENSORRT)
    # 链接 TensorRT 后端库
    target_link_libraries(edge_infer_unified
        tensorrt_backend
        ${TENSORRT_HOME}/lib/x86_64-linux-gnu/libnvinfer.so
        ${TENSORRT_HOME}/lib/x86_64-linux-gnu/libnvinfer_plugin.so
        ${CUDA_HOME}/targets/x86_64-linux/lib/libcudart.so
        ${CUDA_HOME}/targets/x86_64-linux/lib/libcublas.so
        ${CUDA_HOME}/targets/x86_64-linux/lib/libcurand.so
        /usr/lib/x86_64-linux-gnu/libstdc++.so
        dl rt
    )
endif()

# 设置统一库的编译定义
if(USE_ASCEND)
    target_compile_definitions(edge_infer_unified PRIVATE -DUSE_ASCEND)
endif()
if(USE_RKNN)
    target_compile_definitions(edge_infer_unified PRIVATE -DUSE_RKNN)
endif()
if(USE_TENSORRT)
    target_compile_definitions(edge_infer_unified PRIVATE -DUSE_TENSORRT)
endif()

# 设置统一库的包含目录
target_include_directories(edge_infer_unified PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)

if(USE_ASCEND)
    target_include_directories(edge_infer_unified PRIVATE
        ${ASCEND_DDK_PATH}/runtime/include
        /usr/local/Ascend/thirdpart/include
    )
endif()

if(USE_RKNN)
    target_include_directories(edge_infer_unified PRIVATE
        ${RKNN_API_INCLUDE_PATH}
    )
endif()

if(USE_TENSORRT)
    target_include_directories(edge_infer_unified PRIVATE
        ${CUDA_HOME}/targets/x86_64-linux/include
        ${TENSORRT_HOME}/include
        ${TENSORRT_HOME}/include/x86_64-linux-gnu
        ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/tensorrt/engine
        ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/tensorrt/process
        ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/tensorrt/task
    )
endif()


add_executable(infer_oversize src/infer_oversize.cpp)
add_executable(infer_single src/infer_single.cpp)
# add_executable(test_tensorrt src/test_tensorrt.cpp)
# add_executable(test_minimal src/test_minimal.cpp)


# 链接统一动态库
target_link_libraries(infer_oversize edge_infer_unified pthread)
target_link_libraries(infer_single edge_infer_unified pthread)
# target_link_libraries(test_tensorrt edge_infer_unified pthread)
# target_link_libraries(test_minimal edge_infer_unified pthread)

