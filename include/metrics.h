/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: 性能指标结构体。GpuMetricsSummary 为 NVML 采样聚合；RunMetrics 为单次 run 的全量指标。
*/

#pragma once

#include <map>
#include <string>
#include <vector>

struct GpuMetricsSummary {
    double avgGpuUtil = 0.0;
    double maxGpuUtil = 0.0;
    double avgMemUtil = 0.0;
    double maxMemUtil = 0.0;
    double avgMemUsedMb = 0.0;
    double maxMemUsedMb = 0.0;
    double avgPowerW = 0.0;
    double maxPowerW = 0.0;
    double avgTempC = 0.0;
    double maxTempC = 0.0;
    int sampleCount = 0;
};

struct RunMetrics {
    int batchSize = 0;
    int runIndex = 0;
    int frameCount = 0;
    int batchCount = 0;
    double initMs = 0.0;
    double warmupMs = 0.0;
    double endToEndMs = 0.0;
    double fps = 0.0;
    double avgLatencyMsPerFrame = 0.0;
    double avgInferenceMsPerBatch = 0.0;
    double decodeMs = 0.0;
    double preprocessMs = 0.0;
    double inferenceMs = 0.0;
    double outputCopyMs = 0.0;
    double postprocessMs = 0.0;
    GpuMetricsSummary gpu;
    int detectionCount = 0;
    int errorFrameCount = 0;
};

void finalizeRunMetrics(RunMetrics& metrics);
std::map<int, std::vector<RunMetrics>> groupByBatch(const std::vector<RunMetrics>& runs);
