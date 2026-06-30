/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: Markdown 与 CSV 报告写出接口。ReportContext 携带环境/视频/阈值/标定目录等上下文。
*/

#pragma once

#include "frameTypes.h"
#include "metadata.h"
#include "metrics.h"

#include <string>
#include <vector>

struct ReportContext {
    std::string videoPath;
    std::string calibrationDir;
    int batchMin = 1;
    int batchMax = 8;
    int runs = 3;
    int maxFrames = 0;
    int warmupBatches = 10;
    float confThreshold = 0.25f;
    float nmsIouThreshold = 0.45f;
    int maxDetections = 300;
    EnvironmentInfo environment;
};

class ReportWriter {
public:
    ReportWriter(std::string reportDir, bool debug);

    void writeCsv(const std::vector<RunMetrics>& runs);
    void writeMarkdown(const std::vector<RunMetrics>& runs,
                       const ModelMetadata& metadata,
                       const EngineManifest& manifest,
                       const std::vector<Detection>& sanityDetections,
                       const ReportContext& context);

private:
    std::string reportDir_;
    bool debug_;
};
