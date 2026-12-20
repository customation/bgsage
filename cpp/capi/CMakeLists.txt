# Standalone build of the bgsage C API shared library (CPU-only).
#
# Deliberately self-contained so embedders (engine daemons, FFI hosts)
# can build the shim without CUDA or pybind11. The engine core itself is
# NOT described here: it comes from upstream's own cpp/CMakeLists_cpu.txt
# (the bgbot_lib target), so the source list and the optimisation flags
# cannot drift from the build that produces the Python package. At
# upstream-PR time this folds into that file as an optioned target.
cmake_minimum_required(VERSION 3.18)
project(bgsage_capi LANGUAGES C CXX)

# The engine core only: no Python extension, no benchmark executables.
set(BGBOT_BUILD_PYTHON OFF CACHE BOOL "Build the pybind11 Python extension" FORCE)
set(BGBOT_BUILD_APPS OFF CACHE BOOL "Build benchmark/profiler executables" FORCE)
include("${CMAKE_CURRENT_SOURCE_DIR}/../CMakeLists_cpu.txt")

add_library(bgsage_capi SHARED ${BGBOT_CPU_ROOT}/src/capi.cpp)
target_compile_definitions(bgsage_capi PRIVATE BGSAGE_CAPI_BUILD)

# capi.cpp instantiates the header-only Stage 13 engine exactly as
# pybind/bindings.cpp does, so it is compiled with that translation unit's
# options, copied from the bgbot_cpp target in CMakeLists_cpu.txt. Different
# floating-point flags here would mean different numbers than the Python
# package reports for the same position.
if(MSVC)
    target_compile_options(bgsage_capi PRIVATE /O2 /fp:fast /arch:AVX2)
    # bgbot_lib is compiled with /GL; say so instead of letting the linker
    # discover it and restart.
    target_link_options(bgsage_capi PRIVATE /LTCG)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT BGBOT_TARGET_ARCH MATCHES "^(arm64|aarch64)$")
    target_compile_options(bgsage_capi PRIVATE -O3 -ffast-math -funroll-loops -mavx2 -mfma -mf16c)
endif()
target_link_libraries(bgsage_capi PRIVATE bgbot_lib bgbot_cuda_stub)

# Smoke test binary (not installed).
add_executable(capi_smoke ${CMAKE_CURRENT_SOURCE_DIR}/capi_smoke.c)
target_link_libraries(capi_smoke PRIVATE bgsage_capi)
target_include_directories(capi_smoke PRIVATE ${BGBOT_CPU_ROOT}/include)
