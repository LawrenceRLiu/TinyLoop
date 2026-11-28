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
