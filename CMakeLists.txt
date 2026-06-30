#[[
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: CMake 构建脚本，定义 C++17/CUDA 工程、依赖路径与 modelTool/perfTest 两个可执行目标。
    1.1: rpath 用变量而非硬编码绝对路径。
]]

cmake_minimum_required(VERSION 3.24)

# 强制使用 CUDA 12.6 的 nvcc（避免 PATH 中默认 nvcc 12.1 被误用），必须在 project() 之前设置。
if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc)
endif()

project(performanceAnalysis LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 3090 = compute capability 8.6
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- 依赖路径默认值（可被 -D 覆盖）----
if(NOT TensorRT_ROOT)
    set(TensorRT_ROOT /home/Disk-6T/tensorrt)
endif()
if(NOT OpenCV_DIR)
    set(OpenCV_DIR /home/Disk-6T/opencv/build)
endif()
if(NOT CUDA_TOOLKIT_ROOT_DIR)
    set(CUDA_TOOLKIT_ROOT_DIR /usr/local/cuda-12.6)
endif()

set(TENSORRT_INCLUDE_DIR ${TensorRT_ROOT}/include)
set(TENSORRT_LIB_DIR ${TensorRT_ROOT}/targets/x86_64-linux-gnu/lib)

# nlohmann/json 头文件位于 /usr/local/include；FFmpeg 头文件要求 __STDC_CONSTANT_MACROS/__STDC_FORMAT_MACROS
include_directories(${CMAKE_SOURCE_DIR}/include /usr/local/include)
add_compile_definitions(__STDC_CONSTANT_MACROS __STDC_FORMAT_MACROS)

# ---- FFmpeg via pkg-config ----
find_package(PkgConfig REQUIRED)
if(DEFINED ENV{PKG_CONFIG_PATH})
    set(ENV{PKG_CONFIG_PATH} "/usr/local/ffmpeg7/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")
else()
    set(ENV{PKG_CONFIG_PATH} "/usr/local/ffmpeg7/lib/pkgconfig")
endif()
pkg_check_modules(AVFORMAT REQUIRED IMPORTED_TARGET libavformat)
pkg_check_modules(AVCODEC REQUIRED IMPORTED_TARGET libavcodec)
pkg_check_modules(AVUTIL REQUIRED IMPORTED_TARGET libavutil)
message(STATUS "Found FFmpeg: ${AVFORMAT_VERSION} (libavformat ${AVFORMAT_VERSION})")

# ---- OpenCV ----
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
message(STATUS "Found OpenCV: ${OpenCV_VERSION}")

# ---- CUDA runtime ----
find_package(CUDAToolkit REQUIRED)
message(STATUS "Found CUDA toolkit: ${CUDAToolkit_VERSION}")

# ---- NVML（文件名遵循小驼峰，故用 include 而非 find_package）----
include(${CMAKE_SOURCE_DIR}/cmake/findNvml.cmake)
if(NOT NVML_FOUND)
    message(FATAL_ERROR "NVML not found (nvml.h or libnvidia-ml.so missing)")
endif()
message(STATUS "Found NVML: ${NVML_LIBRARY}")

# ---- TensorRT（直接用已知路径）----
if(NOT EXISTS ${TENSORRT_INCLUDE_DIR})
    message(FATAL_ERROR "TensorRT include not found: ${TENSORRT_INCLUDE_DIR}")
endif()
if(NOT EXISTS ${TENSORRT_LIB_DIR})
    message(FATAL_ERROR "TensorRT lib dir not found: ${TENSORRT_LIB_DIR}")
endif()
message(STATUS "Found TensorRT: ${TensorRT_ROOT}")
include_directories(${TENSORRT_INCLUDE_DIR})

# ---- rpath：保证 build 树可执行文件运行时找到 CUDA 12.6 cudart、FFmpeg 与 TensorRT。
#         CUDA 与 TensorRT 路径用变量驱动，便于换机器时通过 -D 覆盖；FFmpeg 路径无独立变量，保留常量。----
set(CUDA_LIB_DIR ${CUDA_TOOLKIT_ROOT_DIR}/lib64)
set(CMAKE_BUILD_RPATH "${CUDA_LIB_DIR};/usr/local/ffmpeg7/lib;${TENSORRT_LIB_DIR}")
set(CMAKE_INSTALL_RPATH "${CUDA_LIB_DIR};/usr/local/ffmpeg7/lib;${TENSORRT_LIB_DIR}")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

# ---- 显式源文件列表（禁止 file(GLOB)）----
# Task 1 阶段：仅包含已实现文件；后续 Task 追加。
set(COMMON_SOURCES
    ${CMAKE_SOURCE_DIR}/src/logger.cpp
    ${CMAKE_SOURCE_DIR}/src/appConfig.cpp
    ${CMAKE_SOURCE_DIR}/src/jsonUtils.cpp
    ${CMAKE_SOURCE_DIR}/src/cudaUtils.cpp)

set(MODELTOOL_SOURCES
    ${CMAKE_SOURCE_DIR}/src/int8Calibrator.cpp
    ${CMAKE_SOURCE_DIR}/src/engineBuilder.cpp
    ${CMAKE_SOURCE_DIR}/src/modelToolMain.cpp)

set(PERFTEST_SOURCES
    ${CMAKE_SOURCE_DIR}/src/gpuPreprocess.cu
    ${CMAKE_SOURCE_DIR}/src/videoDecoder.cpp
    ${CMAKE_SOURCE_DIR}/src/inferRunner.cpp
    ${CMAKE_SOURCE_DIR}/src/postProcessor.cpp
    ${CMAKE_SOURCE_DIR}/src/gpuMonitor.cpp
    ${CMAKE_SOURCE_DIR}/src/metrics.cpp
    ${CMAKE_SOURCE_DIR}/src/reportWriter.cpp
    ${CMAKE_SOURCE_DIR}/src/perfPipeline.cpp
    ${CMAKE_SOURCE_DIR}/src/perfTestMain.cpp)

# 两个目标共享的链接库
set(COMMON_LINK_LIBS
    PkgConfig::AVFORMAT
    PkgConfig::AVCODEC
    PkgConfig::AVUTIL
    ${OpenCV_LIBS}
    CUDA::cudart_static
    CUDA::cuda_driver
    NVML::NVML
    ${TENSORRT_LIB_DIR}/libnvinfer.so
    ${TENSORRT_LIB_DIR}/libnvonnxparser.so)

# ---- modelTool ----
add_executable(modelTool ${COMMON_SOURCES} ${MODELTOOL_SOURCES})
target_link_libraries(modelTool PRIVATE ${COMMON_LINK_LIBS})

# ---- perfTest ----
add_executable(perfTest ${COMMON_SOURCES} ${PERFTEST_SOURCES})
target_link_libraries(perfTest PRIVATE ${COMMON_LINK_LIBS})
