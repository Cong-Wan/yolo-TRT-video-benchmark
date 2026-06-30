/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: 性能指标聚合实现。finalizeRunMetrics 计算 fps/latency；groupByBatch 按 batch 分组。
*/

#include "metrics.h"

#include <stdexcept>

void finalizeRunMetrics(RunMetrics& metrics) {
    if (metrics.frameCount <= 0) {
        throw std::runtime_error("finalizeRunMetrics: frameCount is 0");
    }
    if (metrics.batchCount <= 0) {
        throw std::runtime_error("finalizeRunMetrics: batchCount is 0");
    }
    if (metrics.endToEndMs <= 0.0) {
        throw std::runtime_error("finalizeRunMetrics: endToEndMs is 0");
    }
    metrics.fps = metrics.frameCount / (metrics.endToEndMs / 1000.0);
    metrics.avgLatencyMsPerFrame = metrics.endToEndMs / metrics.frameCount;
    metrics.avgInferenceMsPerBatch = metrics.inferenceMs / metrics.batchCount;
}

std::map<int, std::vector<RunMetrics>> groupByBatch(const std::vector<RunMetrics>& runs) {
    std::map<int, std::vector<RunMetrics>> grouped;
    for (const auto& r : runs) {
        grouped[r.batchSize].push_back(r);
    }
    return grouped;
}
