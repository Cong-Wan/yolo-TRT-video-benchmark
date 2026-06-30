/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: NVML GPU 采样实现。采样线程 200ms 间隔，start 时同步采首样本，stop 聚合。
    1.1: 采样用 cv wait_until 精确可中断等待。
*/

#include "gpuMonitor.h"

#include "logger.h"

#include <nvml.h>

#include <chrono>
#include <stdexcept>
#include <string>

namespace {
constexpr auto kSampleInterval = std::chrono::milliseconds(200);
} // namespace

GpuMonitor::GpuMonitor(bool debug) : debug_(debug) {}

GpuMonitor::~GpuMonitor() {
    stop();
}

void GpuMonitor::sampleOnce(Sample& out) {
    nvmlDevice_t device;
    nvmlReturn_t r = nvmlDeviceGetHandleByIndex_v2(0, &device);
    if (r != NVML_SUCCESS) {
        throw std::runtime_error(std::string("nvmlDeviceGetHandleByIndex failed: ") + nvmlErrorString(r));
    }

    nvmlMemory_t mem{};
    r = nvmlDeviceGetMemoryInfo(device, &mem);
    if (r != NVML_SUCCESS) {
        throw std::runtime_error(std::string("nvmlDeviceGetMemoryInfo failed: ") + nvmlErrorString(r));
    }

    nvmlUtilization_t util{};
    r = nvmlDeviceGetUtilizationRates(device, &util);
    if (r != NVML_SUCCESS) {
        throw std::runtime_error(std::string("nvmlDeviceGetUtilizationRates failed: ") + nvmlErrorString(r));
    }

    unsigned int powerMw = 0;
    r = nvmlDeviceGetPowerUsage(device, &powerMw);
    if (r != NVML_SUCCESS) {
        throw std::runtime_error(std::string("nvmlDeviceGetPowerUsage failed: ") + nvmlErrorString(r));
    }

    unsigned int tempC = 0;
    r = nvmlDeviceGetTemperature(device, NVML_TEMPERATURE_GPU, &tempC);
    if (r != NVML_SUCCESS) {
        throw std::runtime_error(std::string("nvmlDeviceGetTemperature failed: ") + nvmlErrorString(r));
    }

    out.gpuUtil = util.gpu;
    out.memUtil = util.memory;
    out.memUsedBytes = mem.used;
    out.powerMw = powerMw;
    out.tempC = tempC;
}

void GpuMonitor::sampleLoop() {
    Sample s{};
    size_t logged = samples_.size(); // start() 已同步写入首样本，线程日志从后续样本编号继续
    auto nextDeadline = std::chrono::steady_clock::now();
    while (running_.load()) {
        bool sampled = false;
        try {
            sampleOnce(s);
            sampled = true;
        } catch (const std::exception& e) {
            logError(std::string("GPU sample failed: ") + e.what());
        }
        if (sampled && running_.load()) {
            samples_.push_back(s);
            ++logged;
            if (debug_ && (logged <= 10 || logged % 50 == 0)) {
                logDebug("GPU sample[" + std::to_string(logged) +
                         "] gpuUtil=" + std::to_string(s.gpuUtil) +
                         " memUtil=" + std::to_string(s.memUtil) +
                         " memUsedMb=" + std::to_string(s.memUsedBytes / (1024ULL * 1024ULL)) +
                         " powerW=" + std::to_string(s.powerMw / 1000.0) +
                         " tempC=" + std::to_string(s.tempC));
            }
        }
        // 精确等待 kSampleInterval，且可被 stop() 立即唤醒；采样失败不写入旧样本/脏样本。
        nextDeadline += kSampleInterval;
        std::unique_lock<std::mutex> lock(cvMutex_);
        cv_.wait_until(lock, nextDeadline, [this] { return !running_.load(); });
    }
    logDebug("GPU sampleLoop exiting, total samples=" + std::to_string(samples_.size()));
}

void GpuMonitor::start() {
    nvmlReturn_t r = nvmlInit_v2();
    if (r != NVML_SUCCESS) {
        throw std::runtime_error(std::string("nvmlInit_v2 failed: ") + nvmlErrorString(r));
    }
    initialized_ = true;
    logInfo("NVML init passed");

    char name[NVML_DEVICE_NAME_BUFFER_SIZE] = {0};
    nvmlDevice_t device;
    if (nvmlDeviceGetHandleByIndex_v2(0, &device) == NVML_SUCCESS &&
        nvmlDeviceGetName(device, name, sizeof(name)) == NVML_SUCCESS) {
        logInfo("GPU name=" + std::string(name));
    }

    // 立即同步采一个样本，保证短采样窗口也有至少 1 个样本
    Sample first{};
    sampleOnce(first);
    samples_.push_back(first);
    if (debug_) {
        logDebug("GPU sample[1] gpuUtil=" + std::to_string(first.gpuUtil) +
                 " memUtil=" + std::to_string(first.memUtil) +
                 " memUsedMb=" + std::to_string(first.memUsedBytes / (1024ULL * 1024ULL)) +
                 " powerW=" + std::to_string(first.powerMw / 1000.0) +
                 " tempC=" + std::to_string(first.tempC));
    }

    running_.store(true);
    thread_ = std::thread(&GpuMonitor::sampleLoop, this);
}

void GpuMonitor::stop() {
    if (thread_.joinable()) {
        running_.store(false);
        cv_.notify_all();
        thread_.join();
        logDebug("GpuMonitor stopped, sampleCount=" + std::to_string(samples_.size()));
    }
    if (initialized_) {
        nvmlShutdown();
        initialized_ = false;
    }
}

GpuMetricsSummary GpuMonitor::summary() const {
    GpuMetricsSummary m;
    m.sampleCount = static_cast<int>(samples_.size());
    if (samples_.empty()) {
        throw std::runtime_error("GpuMonitor summary with 0 samples");
    }
    double sumGpu = 0, sumMem = 0, sumMemMb = 0, sumPower = 0, sumTemp = 0;
    for (const auto& s : samples_) {
        double gpu = s.gpuUtil;
        double mem = s.memUtil;
        double memMb = s.memUsedBytes / (1024.0 * 1024.0);
        double powerW = s.powerMw / 1000.0;
        double temp = s.tempC;
        sumGpu += gpu;
        sumMem += mem;
        sumMemMb += memMb;
        sumPower += powerW;
        sumTemp += temp;
        m.maxGpuUtil = std::max(m.maxGpuUtil, gpu);
        m.maxMemUtil = std::max(m.maxMemUtil, mem);
        m.maxMemUsedMb = std::max(m.maxMemUsedMb, memMb);
        m.maxPowerW = std::max(m.maxPowerW, powerW);
        m.maxTempC = std::max(m.maxTempC, temp);
    }
    double n = static_cast<double>(samples_.size());
    m.avgGpuUtil = sumGpu / n;
    m.avgMemUtil = sumMem / n;
    m.avgMemUsedMb = sumMemMb / n;
    m.avgPowerW = sumPower / n;
    m.avgTempC = sumTemp / n;
    return m;
}
