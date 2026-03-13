# Compatibility layer CMakeLists.txt

# Compatibility library sources
set(COMPATIBILITY_SOURCES
    cv_draw.hpp
    unified_type.h
    unified_result.h
    json.hpp
    logging.hpp
    unified_config.cpp
    unified_config.h
    unified_status.cpp
    unified_status.h
)

# Create compatibility library as object library
add_library(edge_infer_compatibility OBJECT ${COMPATIBILITY_SOURCES})

# Set include directories for compatibility
target_include_directories(edge_infer_compatibility PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# Export compatibility objects to parent scope
set(COMPATIBILITY_OBJECTS $<TARGET_OBJECTS:edge_infer_compatibility> PARENT_SCOPE)

message(STATUS "Compatibility layer configured")