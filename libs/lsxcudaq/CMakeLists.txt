# lsxcudaq — the only CMake surface allowed to name the quantum SDK.
#
# Default builds return before any SDK discovery: the rest of the repository
# stays source-only and never needs a runtime. The target exists only when the
# operator opts in and supplies a real package.
if(NOT LOGESTIX_ENABLE_CUDAQ)
    return()
endif()

set(CUDAQ_DIR "" CACHE PATH "CUDA-Q package directory or install prefix")
set(CUDAQ_ENABLE_LANGUAGE OFF CACHE BOOL "" FORCE)
# Link the CPU runtime by default so a CPU-only SDK is sufficient; a caller
# may override this cache entry for a different runtime target.
set(CUDAQ_TARGET "qpp-cpu" CACHE STRING "CUDA-Q runtime target")

find_package(CUDAQ CONFIG REQUIRED)

add_library(lsxcudaq STATIC src/cudaq_execution_backend.cpp)
target_include_directories(lsxcudaq
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    SYSTEM PRIVATE ${CUDAQ_INCLUDE_DIR})
target_link_libraries(lsxcudaq
    PUBLIC lsxtaskmosaic
    PRIVATE cudaq::cudaq cudaq::cudaq-builder)