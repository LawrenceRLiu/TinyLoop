cmake_minimum_required(VERSION 3.24)

project(InferenceEngine LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_test csrc/test.cu)

target_link_libraries(cuda_test PRIVATE
    CUDA::cudart
)

target_compile_options(cuda_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

enable_testing()
add_test(NAME cuda_test COMMAND cuda_test)

# Build after the pinned llama.cpp shared libraries (see README).
option(BUILD_INKLING_ENGINE "Build the packed Inkling Python backend" ON)
if(BUILD_INKLING_ENGINE)
    set(LLAMA_ROOT "${CMAKE_SOURCE_DIR}/baselines/llama.cpp")
    execute_process(COMMAND git -C "${LLAMA_ROOT}" rev-parse HEAD
        OUTPUT_VARIABLE LLAMA_REV OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    if(NOT LLAMA_REV STREQUAL "f5e6915c28f10330885fcb9243a93ae98d3115ab")
        message(FATAL_ERROR "Build the pinned llama.cpp revision documented in README.md")
    endif()
    set(LLAMA_LIB "${LLAMA_ROOT}/build/bin")
    set(Python3_EXECUTABLE "${CMAKE_SOURCE_DIR}/.venv/bin/python")
    find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c
        "import sysconfig; print(sysconfig.get_path('purelib') + '/torch/include')"
        OUTPUT_VARIABLE TORCH_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    find_package(OpenMP REQUIRED)
    Python3_add_library(_inkling MODULE
        csrc/inkling.cpp csrc/short_convolution.cu csrc/rms_norm.cu csrc/attention_decode.cu
        csrc/moe_decode.cu csrc/fused_loop_ops.cu csrc/cpu_nvfp4_moe.cpp
    )
    set_source_files_properties(csrc/cpu_nvfp4_moe.cpp PROPERTIES
        COMPILE_OPTIONS "-O3;-march=native"
    )
    set_target_properties(_inkling PROPERTIES CXX_VISIBILITY_PRESET hidden)
    target_include_directories(_inkling PRIVATE "${TORCH_INCLUDE}" "${LLAMA_ROOT}/include" "${LLAMA_ROOT}/ggml/include" "${LLAMA_ROOT}/ggml/src")
    target_link_libraries(_inkling PRIVATE CUDA::cudart OpenMP::OpenMP_CXX)
    foreach(lib llama ggml ggml-base ggml-cpu ggml-cuda)
        find_library(${lib}_PATH NAMES ${lib} PATHS "${LLAMA_LIB}" NO_DEFAULT_PATH REQUIRED)
        target_link_libraries(_inkling PRIVATE "${${lib}_PATH}")
    endforeach()

    add_library(cpu_splits SHARED csrc/cpu_splits.cpp)
    target_include_directories(cpu_splits PRIVATE "${LLAMA_ROOT}/ggml/include" "${CUDAToolkit_INCLUDE_DIRS}")
    target_link_options(cpu_splits PRIVATE -Wl,--no-as-needed)
    target_link_libraries(cpu_splits PRIVATE "${ggml-cpu_PATH}" "${ggml-base_PATH}" ${CMAKE_DL_LIBS})
endif()
