/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: 帧与数据传递类型定义。
    - LetterboxParams：letterbox 缩放参数，由 CPU/GPU 预处理共享，后处理用于坐标还原。
    - GpuFrame：解码线程输出的 NV12 GPU 帧（FFmpeg AVFrame 引用 + plane 指针/linesize）。
    - BatchResult：推理线程产出的 batch 输出，供后处理线程消费。
    - Detection：单个检测结果。
    （GpuFrame 依赖 FFmpeg AVFrame，仅在实现文件中包含；此处给出数据布局）
*/

#pragma once

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

#include <cstdint>
#include <memory>
#include <vector>

struct LetterboxParams {
    int originalWidth = 0;
    int originalHeight = 0;
    int inputWidth = 0;
    int inputHeight = 0;
    float scale = 0.0f;
    int resizedWidth = 0;
    int resizedHeight = 0;
    int padX = 0;
    int padY = 0;
};

struct GpuFrame {
    int64_t frameId = 0;
    int width = 0;
    int height = 0;
    AVPixelFormat pixelFormat = AV_PIX_FMT_NONE;
    AVPixelFormat swFormat = AV_PIX_FMT_NONE;
    AVColorRange colorRange = AVCOL_RANGE_UNSPECIFIED;
    AVColorSpace colorSpace = AVCOL_SPC_UNSPECIFIED;
    uint8_t* data0 = nullptr; // Y plane
    uint8_t* data1 = nullptr; // UV plane
    int linesize0 = 0;
    int linesize1 = 0;
    std::shared_ptr<AVFrame> frameRef; // 保持 AVFrame 引用，直到下游处理完成
};

struct Detection {
    int64_t frameId = 0;
    int classId = 0;
    float confidence = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
};

struct BatchResult {
    int batchId = 0;
    std::vector<int64_t> frameIds;
    std::vector<LetterboxParams> letterboxParams;
    int realFrameCount = 0;
    std::vector<float> hostOutput;
    double preprocessMs = 0.0;
    double inferenceMs = 0.0;
    double outputCopyMs = 0.0;
};
