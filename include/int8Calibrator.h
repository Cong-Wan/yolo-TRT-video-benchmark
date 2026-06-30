/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: TensorRT INT8 EntropyCalibrator2。负责扫描标定图片、CPU 预处理
    (BGR->RGB, letterbox 640, pad 114, INTER_LINEAR, NCHW, /255) 并提供 batch 给 TensorRT，
    以及 calibration cache 的读写。同时提供 self-check 用于扫描与首 batch 预处理验证。
*/

#pragma once

#include "cudaUtils.h"

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstddef>
#include <string>
#include <vector>

class Int8Calibrator : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    Int8Calibrator(std::string calibDir, std::string cachePath, int batchSize,
                   int inputWidth, int inputHeight, bool debugEnabled);
    ~Int8Calibrator() override = default;

    int getBatchSize() const noexcept override;
    bool getBatch(void* bindings[], const char* names[], int nbBindings) noexcept override;
    const void* readCalibrationCache(std::size_t& length) noexcept override;
    void writeCalibrationCache(const void* ptr, std::size_t length) noexcept override;

    size_t imageCount() const;
    void selfCheck();

private:
    struct Letterbox {
        float scale = 0.0f;
        int resizedWidth = 0;
        int resizedHeight = 0;
        int padX = 0;
        int padY = 0;
    };

    void scanImages();
    Letterbox preprocessImage(const std::string& path, float* dst);
    void ensureHostBuffer();
    void loadCacheIfPresent();

    std::string calibDir_;
    std::string cachePath_;
    int batchSize_ = 0;
    int inputWidth_ = 0;
    int inputHeight_ = 0;
    bool debug_ = false;

    std::vector<std::string> imagePaths_;
    std::vector<char> cacheBuffer_;
    bool cacheLoaded_ = false;
    size_t cursor_ = 0;

    DeviceBuffer deviceBuffer_;
    std::vector<float> hostBuffer_;
};
