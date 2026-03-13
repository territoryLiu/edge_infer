# Oversize processing extension CMakeLists.txt

# Oversize extension sources
set(OVERSIZE_SOURCES
    image_slicer.cpp
    image_slicer.h
    result_merger.cpp
    result_merger.h
    oversize_processor.cpp
    oversize_processor.h
)

# Create oversize library as object library
add_library(edge_infer_oversize OBJECT ${OVERSIZE_SOURCES})

# Export oversize objects to parent scope
set(OVERSIZE_OBJECTS $<TARGET_OBJECTS:edge_infer_oversize> PARENT_SCOPE)

message(STATUS "Oversize extension configured")