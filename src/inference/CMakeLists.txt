# Inference layer CMakeLists.txt

# Inference library sources
set(INFERENCE_SOURCES
    infer_base.h
    infer_base.cpp
    task_type.h
    task_factory.cpp
    task_factory.h
    backend_factory.h
    backend_factory.cpp
)

# Create inference library as object library
add_library(edge_infer_inference OBJECT ${INFERENCE_SOURCES})

# Set include directories for inference
target_include_directories(edge_infer_inference PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../backends/tensorrt
)

# 条件包含后端特定的头文件路径
if(USE_TENSORRT)
    target_include_directories(edge_infer_inference PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../backends/tensorrt/engine
        ${CMAKE_CURRENT_SOURCE_DIR}/../backends/tensorrt/process
        ${CMAKE_CURRENT_SOURCE_DIR}/../backends/tensorrt/task
    )
endif()

# 设置编译定义，确保BackendFactory能正确识别启用的后端
if(USE_TENSORRT)
    target_compile_definitions(edge_infer_inference PRIVATE -DUSE_TENSORRT)
endif()

if(USE_RKNN)
    target_compile_definitions(edge_infer_inference PRIVATE -DUSE_RKNN)
endif()

if(USE_ASCEND)
    target_compile_definitions(edge_infer_inference PRIVATE -DUSE_ASCEND)
endif()

# Export inference objects to parent scope
set(INFERENCE_OBJECTS $<TARGET_OBJECTS:edge_infer_inference> PARENT_SCOPE)

message(STATUS "Inference layer configured")