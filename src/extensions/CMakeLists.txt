# Extensions layer CMakeLists.txt

# Add oversize processing extension
add_subdirectory(oversize)

# Export extensions objects to parent scope
set(EXTENSIONS_OBJECTS ${OVERSIZE_OBJECTS} PARENT_SCOPE)

message(STATUS "Extensions layer configured")