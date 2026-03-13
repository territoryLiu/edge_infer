# TensorRT Process CMakeLists.txt

# 根据USE_CUDA_PROCESS选项决定使用CUDA还是CPU处理
if(USE_CUDA_PROCESS)
    message(STATUS "Using CUDA for TensorRT preprocessing and postprocessing")
    set(PROCESS_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda_preprocess.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda_postprocess.cu
    )
else()
    message(STATUS "Using CPU for TensorRT preprocessing and postprocessing")
    # 不再需要单独的CPU预处理和后处理源文件
    # 它们的实现已经被移到task目录下的对应文件中
    set(PROCESS_SOURCES
        # 空列表，因为CPU处理的实现已在task目录下
    )
endif()

# Set global property for parent CMakeLists.txt
set_property(GLOBAL PROPERTY TENSORRT_PROCESS_SOURCES ${PROCESS_SOURCES})