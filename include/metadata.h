/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: 基础常量与 metadata/manifest 结构体。
    - paths 命名空间：本机已确认的依赖路径常量，供 self-check 与运行时校验使用。
    - 模型常量：固定输入尺寸、通道、输出维度等。
    - 结构体：ModelMetadata / EngineManifestEntry / EnvironmentInfo / EngineManifest。
*/

#pragma once

#include <array>
#include <string>
#include <vector>

namespace paths {
// TensorRT
constexpr const char* tensorRtRoot = "/home/Disk-6T/tensorrt";
constexpr const char* tensorRtInclude = "/home/Disk-6T/tensorrt/include";
constexpr const char* tensorRtLib = "/home/Disk-6T/tensorrt/targets/x86_64-linux-gnu/lib";

// OpenCV
constexpr const char* openCvDir = "/home/Disk-6T/opencv/build";

// CUDA
constexpr const char* cudaRoot = "/usr/local/cuda-12.6";

// FFmpeg 7
constexpr const char* ffmpegRoot = "/usr/local/ffmpeg7";
constexpr const char* ffmpegPkgConfig = "/usr/local/ffmpeg7/lib/pkgconfig";

// NVML
constexpr const char* nvmlHeader = "/usr/local/cuda-12.6/targets/x86_64-linux/include/nvml.h";
constexpr const char* nvmlLib = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so";

// 其它
constexpr const char* nlohmannJson = "/usr/local/include/nlohmann/json.hpp";
constexpr const char* pythonExe = "/home/Disk-6T/miniconda3/envs/AISentinel/bin/python";
constexpr const char* calibrationDir = "/home/Disk-6T/Datasets/person_head_upbody_int8_images";
constexpr const char* testVideo = "/home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4";
} // namespace paths

// 固定模型常量（与 recipe 已确认事实一致）
constexpr int modelInputWidth = 640;
constexpr int modelInputHeight = 640;
constexpr int modelChannelCount = 3;
constexpr int modelOutputChannels = 7;
constexpr int modelAnchorCount = 8400;
constexpr int modelClassCount = 3;

struct ModelMetadata {
    std::string modelPath;
    std::string onnxPath;
    std::string modelSha256;
    std::string task;
    int inputWidth = 0;
    int inputHeight = 0;
    std::string inputName;
    std::string inputLayout;
    std::string outputName;
    std::array<int, 3> outputShapeFor640 = {0, 0, 0};
    std::string boxLayout;
    int classCount = 0;
    std::vector<std::string> classNames;
    std::vector<int> stride;
};

struct EngineManifestEntry {
    int batchSize = 0;
    std::string enginePath;
    std::vector<int> inputShape;
    std::vector<int> outputShape;
};

struct EnvironmentInfo {
    std::string gpuName;
    std::string driverVersion;
    std::string cudaRuntimeVersion;
    std::string tensorRtVersion;
    std::string ffmpegVersion;
    std::string opencvVersion;
};

struct EngineManifest {
    std::string modelPath;
    std::string modelSha256;
    std::string onnxPath;
    std::string metadataPath;
    std::string inputName;
    std::string outputName;
    int inputWidth = 0;
    int inputHeight = 0;
    std::string inputLayout;
    std::string tensorRtVersion;
    std::string cudaVersion;
    std::string calibrationCachePath;
    std::string buildTimeUtc;
    std::vector<EngineManifestEntry> engines;
};
