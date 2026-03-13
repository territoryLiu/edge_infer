# TensorRT Task CMakeLists.txt

set(TASK_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/base.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/detect.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/segment.cpp
)

# Set global property for parent CMakeLists.txt
set_property(GLOBAL PROPERTY TENSORRT_TASK_SOURCES ${TASK_SOURCES})