# 编译Ascend相关源文件为对象库

# Ascend处理选项
option(USE_AIPP_PROCESS "Use AIPP for preprocessing" OFF)

add_library(ascend_engine OBJECT
    engine/ascend_engine.cpp
)

add_library(ascend_task OBJECT
    task/base.cpp
    task/detect.cpp
    task/segment.cpp
)

# 导出对象列表给父级
set(ASCEND_OBJECTS
    $<TARGET_OBJECTS:ascend_engine>
    $<TARGET_OBJECTS:ascend_task>
    PARENT_SCOPE)

# 启用 DVPP 接口
target_compile_definitions(ascend_engine PRIVATE ENABLE_DVPP_INTERFACE)

# 如果启用AIPP处理，添加相应的编译定义
if(USE_AIPP_PROCESS)
    target_compile_definitions(ascend_engine PRIVATE -DUSE_AIPP_PROCESS)
    target_compile_definitions(ascend_task PRIVATE -DUSE_AIPP_PROCESS)
endif()

# 设置链接目录（可选，也可以在主文件中统一设置）
link_directories(
    ${ASCEND_LIB_PATH}
    /usr/local/Ascend/thirdpart/lib
)

message(STATUS "Ascend module configured: ${ASCEND_OBJECTS}")