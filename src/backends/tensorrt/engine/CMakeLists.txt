# TensorRT Engine CMakeLists.txt

set(ENGINE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/tensorrt_engine.cpp
)

# Set global property for parent CMakeLists.txt
set_property(GLOBAL PROPERTY TENSORRT_ENGINE_SOURCES ${ENGINE_SOURCES})