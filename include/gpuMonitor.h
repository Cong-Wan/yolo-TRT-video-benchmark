/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: NVML GPU 采样线程接口。200ms 间隔采集 utilization/memory/power/temperature，
    start 时立即同步采一个样本，stop 后聚合为 GpuMetricsSummary。
    1.1: 采样改为 condition_variable 可中断精确等待。
*/

#pragma once

#include "metrics.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

class GpuMonitor {
public:
    explicit GpuMonitor(bool debug);
    ~GpuMonitor();

    GpuMonitor(const GpuMonitor&) = delete;
    GpuMonitor& operator=(const GpuMonitor&) = delete;

    void start();
    void stop();
    GpuMetricsSummary summary() const;

private:
    struct Sample {
        unsigned int gpuUtil;
        unsigned int memUtil;
        unsigned long long memUsedBytes;
        unsigned int powerMw;
        unsigned int tempC;
    };

    void sampleOnce(Sample& out);
    void sampleLoop();

    bool debug_;
    std::vector<Sample> samples_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    bool initialized_ = false;
    std::mutex cvMutex_;
    std::condition_variable cv_;
};
