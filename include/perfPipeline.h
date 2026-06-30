/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: 性能测试流水线接口。声明 PerformanceTestResult 与 runPerformanceTest。
*/

#pragma once

#include "frameTypes.h"
#include "metadata.h"
#include "metrics.h"
#include "appConfig.h"

struct PerformanceTestResult {
    std::vector<RunMetrics> runs;
    std::vector<Detection> sanityDetections; // 后处理线程汇总的前 10 个检测
    EngineManifest manifest;                 // 加载并校验后的 manifest
    EnvironmentInfo environment;             // 运行前采集的环境信息
};

PerformanceTestResult runPerformanceTest(const PerfTestConfig& config, const ModelMetadata& metadata);
