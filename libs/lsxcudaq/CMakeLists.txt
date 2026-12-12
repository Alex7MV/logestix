# lsxcudaq — the only CMake surface allowed to name the quantum SDK.
#
# Default builds return before any SDK discovery: the rest of the repository
# stays source-only and never needs a runtime. The target exists only when the
# operator opts in and supplies a real package.
#
# Two compilers, one deliberate boundary. NVIDIA ships the CUDA-Q binaries
# built against libc++ (`std::__1`), while this repository is a libstdc++
# build, so `libcudaq` cannot be linked into a project TU. The CUDA-Q-facing
# code therefore lives in `abi/lsx_cudaq_shim.cpp`, compiled by the compiler
# the package ships (`lib/llvm/bin/clang++`, `-stdlib=libc++`), and exposes a
# plain C contract. `src/` is ordinary project C++ that `dlopen`s that shared
# object: no std type, exception or allocation crosses the boundary.
if(NOT LOGESTIX_ENABLE_CUDAQ)
    return()
endif()

set(CUDAQ_DIR "" CACHE PATH "CUDA-Q package directory or install prefix")
set(CUDAQ_ENABLE_LANGUAGE OFF CACHE BOOL "" FORCE)
# Link the CPU runtime by default so a CPU-only SDK is sufficient; a caller
# may override this cache entry for a different runtime target.
set(CUDAQ_TARGET "qpp-cpu" CACHE STRING "CUDA-Q runtime target")

find_package(CUDAQ CONFIG REQUIRED)

# ── The shim: CUDA-Q's own compiler and standard library ─────────────────────
# `CUDAQ_INCLUDE_DIR` is `<prefix>/include`, so `<prefix>/lib/llvm/bin/clang++`
# is the compiler NVIDIA used to build the runtime. The prebuilt distribution
# always carries it; a source build that does not is refused with a reason
# instead of a link error hundreds of lines later.
get_filename_component(_lsx_cudaq_prefix "${CUDAQ_INCLUDE_DIR}/.." ABSOLUTE)
set(CUDAQ_SHIM_COMPILER
    "${_lsx_cudaq_prefix}/lib/llvm/bin/clang++"
    CACHE FILEPATH "C++ compiler used for the CUDA-Q ABI shim")
if(NOT EXISTS "${CUDAQ_SHIM_COMPILER}")
    message(FATAL_ERROR
        "lsxcudaq: CUDA-Q's own clang++ is required for the ABI shim "
        "(expected at ${CUDAQ_SHIM_COMPILER}). The CUDA-Q runtime is a "
        "libc++ build; set CUDAQ_SHIM_COMPILER to a clang++ that ships a "
        "matching libc++.")
endif()

set(_lsx_cudaq_shim "${CMAKE_CURRENT_BINARY_DIR}/liblsx_cudaq_shim.so")
set(_lsx_cudaq_shim_libs
    -lcudaq
    -lcudaq-builder
    -lcudaq-common
    -lcudaq-operator
    -lcudaq-logger
    -lcudaq-mlir-runtime
    -lcudaq-em-default
    -lcudaq-platform-default)
# The NVQIR plugins are loaded by name at run time; pinning the one for the
# configured CUDA-Q target keeps a missing plugin a *probe* failure (the test
# then SKIPs with the plugin's own message) instead of a link failure.
if(CUDAQ_TARGET STREQUAL "nvidia")
    list(APPEND _lsx_cudaq_shim_libs
        -Wl,--no-as-needed -lnvqir-custatevec-fp32 -Wl,--as-needed)
elseif(CUDAQ_TARGET STREQUAL "qpp-cpu")
    list(APPEND _lsx_cudaq_shim_libs
        -Wl,--no-as-needed -lnvqir-qpp -Wl,--as-needed)
endif()

add_custom_command(
    OUTPUT "${_lsx_cudaq_shim}"
    COMMAND "${CUDAQ_SHIM_COMPILER}"
            -std=c++20 -O2 -fPIC -shared -stdlib=libc++
            # Plugins resolve their QIR symbols from the loading image, so the
            # shim exports its own dynamic symbols (`-rdynamic` equivalent).
            -rdynamic
            -o "${_lsx_cudaq_shim}"
            "${CMAKE_CURRENT_SOURCE_DIR}/abi/lsx_cudaq_shim.cpp"
            "-I${CMAKE_CURRENT_SOURCE_DIR}/abi"
            "-I${CUDAQ_INCLUDE_DIR}"
            "-L${_lsx_cudaq_prefix}/lib"
            "-Wl,-rpath,${_lsx_cudaq_prefix}/lib"
            ${_lsx_cudaq_shim_libs}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/abi/lsx_cudaq_shim.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/abi/lsx_cudaq_shim.h"
    COMMENT "Building the CUDA-Q ABI shim with CUDA-Q's own clang++"
    VERBATIM)
add_custom_target(lsx_cudaq_shim ALL DEPENDS "${_lsx_cudaq_shim}")

# ── The adapter: this repository's compiler, the repository's ABI ────────────
add_library(lsxcudaq STATIC
    src/cudaq_execution_backend.cpp
    src/cudaq_shim_loader.cpp)
add_dependencies(lsxcudaq lsx_cudaq_shim)
target_include_directories(lsxcudaq
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/abi")
target_compile_definitions(lsxcudaq PRIVATE
    "LSX_QUANTUM_SHIM_PATH=\"${_lsx_cudaq_shim}\"")
target_link_libraries(lsxcudaq
    PUBLIC lsxtaskmosaic
    PRIVATE ${CMAKE_DL_LIBS})

# Consumers (today: `test_lsxcudaq_backend`) locate the shim through this
# variable, so the build tree path lives in one place.
set(LSX_QUANTUM_SHIM_FILE "${_lsx_cudaq_shim}" PARENT_SCOPE)
set(LSX_QUANTUM_SHIM_FILE "${_lsx_cudaq_shim}" CACHE INTERNAL
    "CUDA-Q ABI shim built by lsxcudaq")
