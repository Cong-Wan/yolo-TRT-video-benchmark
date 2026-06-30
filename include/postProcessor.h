/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: YOLOv8 后处理接口。解析 output0 [B,7,8400]、阈值过滤、坐标还原、class-aware NMS。
    1.1: process 输出错误帧数。
*/

#pragma once

#include "frameTypes.h"
#include "metadata.h"

#include <vector>

struct PostProcessOptions {
    float confThreshold = 0.25f;
    float nmsIouThreshold = 0.45f;
    int maxDetections = 300;
    bool debug = false;
};

class PostProcessor {
public:
    PostProcessor(PostProcessOptions options, ModelMetadata metadata);

    // process 解析 batch 输出；errorFrameCount 输出该 batch 内含 NaN/Inf 的帧数（这些帧被跳过）。
    std::vector<Detection> process(const BatchResult& result, int& errorFrameCount);

private:
    PostProcessOptions options_;
    ModelMetadata metadata_;
};
