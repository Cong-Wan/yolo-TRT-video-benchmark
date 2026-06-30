/*
Author: wilbur
Version: 1.2
Date: 2026-06-27
Description: 性能测试多线程流水线。解码/推理/后处理/NVML 四线程，通过有界队列串联，
    每个 batch/run 采集阶段耗时与 GPU 指标，聚合为 RunMetrics。返回完整结果供报告写出。
    1.1: 修复 endToEndMs 计时口径、异常标志原子化、真实帧数显式传递、补充详细日志。
    1.2: 适配 postProcessor process 新签名，累计 errorFrameCount。
*/

#include "perfPipeline.h"

#include "appConfig.h"
#include "boundedQueue.h"
#include "cudaUtils.h"
#include "gpuMonitor.h"
#include "gpuPreprocess.h"
#include "inferRunner.h"
#include "jsonUtils.h"
#include "logger.h"
#include "metadata.h"
#include "metrics.h"
#include "postProcessor.h"
#include "videoDecoder.h"

#include <NvInfer.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <opencv2/core/version.hpp>

extern "C" {
#include <libavutil/avutil.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}

#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string trtVersionString() {
    return std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
           std::to_string(NV_TENSORRT_PATCH);
}

std::string cudaRuntimeVersionString() {
    int version = 0;
    cudaRuntimeGetVersion(&version);
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

EnvironmentInfo collectEnvironment() {
    EnvironmentInfo env;
    nvmlReturn_t r = nvmlInit_v2();
    if (r != NVML_SUCCESS) {
        throw std::runtime_error(std::string("collectEnvironment nvmlInit failed: ") + nvmlErrorString(r));
    }
    nvmlDevice_t device;
    if (nvmlDeviceGetHandleByIndex_v2(0, &device) == NVML_SUCCESS) {
        char name[NVML_DEVICE_NAME_BUFFER_SIZE] = {0};
        char driver[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE] = {0};
        nvmlDeviceGetName(device, name, sizeof(name));
        nvmlSystemGetDriverVersion(driver, sizeof(driver));
        env.gpuName = name;
        env.driverVersion = driver;
    }
    nvmlShutdown();

    env.cudaRuntimeVersion = cudaRuntimeVersionString();
    env.tensorRtVersion = trtVersionString();
    env.ffmpegVersion = av_version_info() ? av_version_info() : std::string("unknown");
    env.opencvVersion = std::string(CV_VERSION);
    return env;
}

std::string enginePathForBatch(const EngineManifest& manifest, int batch) {
    for (const auto& e : manifest.engines) {
        if (e.batchSize == batch) {
            return e.enginePath;
        }
    }
    throw std::runtime_error("manifest missing engine for batch " + std::to_string(batch));
}

struct RunState {
    PerfTestConfig config;
    ModelMetadata metadata;
    int batchSize = 0;

    // 阶段累计耗时
    double decodeMs = 0.0;
    double preprocessMs = 0.0;
    double inferenceMs = 0.0;
    double outputCopyMs = 0.0;
    double postprocessMs = 0.0;

    int frameCount = 0;
    int batchCount = 0;
    int detectionCount = 0;
    int errorFrameCount = 0;
    std::vector<Detection> detections;

    // 线程间异常：用原子标志做快速退出，exception_ptr 由锁保护供主线程 rethrow
    std::atomic<bool> hasException{false};
    std::exception_ptr pendingException;
    std::mutex exceptionMutex;

    void setException(const char* where) {
        std::lock_guard<std::mutex> lock(exceptionMutex);
        if (!pendingException) {
            logError(std::string("pipeline exception in ") + where);
            pendingException = std::current_exception();
            hasException.store(true);
        }
    }
};

// 从共享 FFmpeg hw device context 取出 CUcontext（供各工作线程 cuCtxSetCurrent）。
CUcontext sharedCudaContext(AVBufferRef* sharedHwCtx) {
    AVHWDeviceContext* devCtx = reinterpret_cast<AVHWDeviceContext*>(sharedHwCtx->data);
    AVCUDADeviceContext* cudaDevCtx = reinterpret_cast<AVCUDADeviceContext*>(devCtx->hwctx);
    return cudaDevCtx->cuda_ctx;
}

std::string fmtMs(double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << v;
    return os.str();
}

void decodeThread(RunState& state, BoundedQueue<GpuFrame>& queue, AVBufferRef* sharedHwCtx) {
    try {
        CUcontext ctx = sharedCudaContext(sharedHwCtx);
        CUresult rc = cuCtxSetCurrent(ctx);
        if (rc != CUDA_SUCCESS) {
            throw std::runtime_error("decodeThread cuCtxSetCurrent failed: " + std::to_string(rc));
        }
        logDebug("decodeThread started, maxFrames=" + std::to_string(state.config.maxFrames));
        auto t0 = std::chrono::steady_clock::now();
        VideoDecoder decoder(state.config.video, state.config.maxFrames, state.config.debug, sharedHwCtx);
        decoder.open();
        GpuFrame frame;
        while (true) {
            if (state.hasException.load()) {
                logDebug("decodeThread exiting due to exception flag");
                break;
            }
            if (!decoder.readFrame(frame)) {
                break;
            }
            queue.push(frame);
            if (state.config.maxFrames > 0 && static_cast<int>(frame.frameId + 1) >= state.config.maxFrames) {
                logDebug("decodeThread reached maxFrames=" + std::to_string(state.config.maxFrames));
                break;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        state.decodeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        logDebug("decodeThread done, decoded frameId up to " + std::to_string(frame.frameId) +
                 " decodeMs=" + fmtMs(state.decodeMs));
    } catch (...) {
        state.setException("decodeThread");
    }
    queue.close();
}

void inferThread(RunState& state, BoundedQueue<GpuFrame>& inQueue, BoundedQueue<BatchResult>& outQueue,
                 InferRunner& runner, AVBufferRef* sharedHwCtx) {
    try {
        CUcontext ctx = sharedCudaContext(sharedHwCtx);
        CUresult rc = cuCtxSetCurrent(ctx);
        if (rc != CUDA_SUCCESS) {
            throw std::runtime_error("inferThread cuCtxSetCurrent failed: " + std::to_string(rc));
        }
        logDebug("inferThread started, batchSize=" + std::to_string(state.batchSize));
        std::vector<GpuFrame> batch;
        batch.reserve(state.batchSize);
        while (true) {
            if (state.hasException.load()) {
                logDebug("inferThread exiting due to exception flag");
                break;
            }
            GpuFrame frame;
            if (!inQueue.pop(frame)) {
                break;
            }
            batch.push_back(frame);
            if (static_cast<int>(batch.size()) == state.batchSize) {
                BatchResult result = runner.inferBatch(batch, nullptr);
                result.batchId = state.batchCount;
                // 满 batch：真实帧数 = batchSize（inferBatch 已设 result.realFrameCount=batchSize）
                result.frameIds.clear();
                for (const auto& f : batch) {
                    result.frameIds.push_back(f.frameId);
                }
                state.preprocessMs += result.preprocessMs;
                state.inferenceMs += result.inferenceMs;
                state.outputCopyMs += result.outputCopyMs;
                ++state.batchCount;
                logDebug("inferThread emitted full batch " + std::to_string(result.batchId) +
                         " realFrameCount=" + std::to_string(result.realFrameCount));
                outQueue.push(std::move(result));
                batch.clear();
            }
        }
        // 尾帧不足 batch：复制最后一帧补齐，但真实帧数显式记录为补齐前的数量；
        // 若因异常标志退出循环，不再 flush 尾 batch，避免异常路径继续向下游队列写入。
        if (!state.hasException.load() && !batch.empty()) {
            int realFrames = static_cast<int>(batch.size()); // 补齐前真实帧数
            while (static_cast<int>(batch.size()) < state.batchSize) {
                batch.push_back(batch.back());
            }
            BatchResult result = runner.inferBatch(batch, nullptr);
            result.batchId = state.batchCount;
            result.realFrameCount = realFrames; // 真实帧数，postProcessor 直接信任，无需去重推断
            result.frameIds.clear();
            for (const auto& f : batch) {
                result.frameIds.push_back(f.frameId);
            }
            state.preprocessMs += result.preprocessMs;
            state.inferenceMs += result.inferenceMs;
            state.outputCopyMs += result.outputCopyMs;
            ++state.batchCount;
            logDebug("inferThread emitted tail batch " + std::to_string(result.batchId) +
                     " realFrameCount=" + std::to_string(realFrames) +
                     " paddedTo=" + std::to_string(state.batchSize));
            outQueue.push(std::move(result));
            batch.clear();
        }
        logDebug("inferThread done, batchCount=" + std::to_string(state.batchCount) +
                 " preprocessMs=" + fmtMs(state.preprocessMs) +
                 " inferenceMs=" + fmtMs(state.inferenceMs) +
                 " outputCopyMs=" + fmtMs(state.outputCopyMs));
    } catch (...) {
        state.setException("inferThread");
    }
    outQueue.close();
}

void postProcessThread(RunState& state, BoundedQueue<BatchResult>& inQueue) {
    try {
        PostProcessOptions opts;
        opts.confThreshold = state.config.confThreshold;
        opts.nmsIouThreshold = state.config.nmsIouThreshold;
        opts.maxDetections = state.config.maxDetections;
        opts.debug = state.config.debug;
        PostProcessor pp(opts, state.metadata);

        logDebug("postProcessThread started");
        auto t0 = std::chrono::steady_clock::now();
        BatchResult result;
        while (true) {
            if (state.hasException.load()) {
                logDebug("postProcessThread exiting due to exception flag");
                break;
            }
            if (!inQueue.pop(result)) {
                break;
            }
            // 真实帧数由 inferThread 显式写入，直接信任，不再做去重推断
            int batchErrors = 0;
            std::vector<Detection> dets = pp.process(result, batchErrors);
            state.errorFrameCount += batchErrors;
            state.frameCount += result.realFrameCount;
            logDebug("postProcessThread batch " + std::to_string(result.batchId) +
                     " realFrameCount=" + std::to_string(result.realFrameCount) +
                     " errorFrames=" + std::to_string(batchErrors) +
                     " detections=" + std::to_string(dets.size()));
            state.detectionCount += static_cast<int>(dets.size());
            for (const auto& d : dets) {
                if (state.detections.size() < 10) {
                    state.detections.push_back(d);
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        state.postprocessMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        logDebug("postProcessThread done, frameCount=" + std::to_string(state.frameCount) +
                 " detectionCount=" + std::to_string(state.detectionCount) +
                 " postprocessMs=" + fmtMs(state.postprocessMs));
    } catch (...) {
        state.setException("postProcessThread");
    }
}

struct RunOutcome {
    RunMetrics metrics;
    std::vector<Detection> detections;
};

RunOutcome runOnce(int batchSize, int runIndex, const PerfTestConfig& config, const ModelMetadata& metadata,
                   const EngineManifest& manifest, AVBufferRef* sharedHwCtx) {
    RunState state;
    state.config = config;
    state.metadata = metadata;
    state.batchSize = batchSize;

    std::string enginePath = enginePathForBatch(manifest, batchSize);

    // 设计说明（代码审查 Medium4）：InferRunner 在主线程完成 load+warmup，随后被 inferThread
    // 跨线程复用（同一 CUDA stream）。load/warmup 完成于线程启动前、runner 销毁于 join 后，
    // 时序安全；此处显式记录，便于未来引入多推理线程时复核。
    InferRunner runner(enginePath, metadata, batchSize, config.debug);
    auto initStart = std::chrono::steady_clock::now();
    runner.load();
    auto initEnd = std::chrono::steady_clock::now();
    double initMs = std::chrono::duration<double, std::milli>(initEnd - initStart).count();

    auto warmupStart = std::chrono::steady_clock::now();
    runner.warmup(config.warmupBatches);
    auto warmupEnd = std::chrono::steady_clock::now();
    double warmupMs = std::chrono::duration<double, std::milli>(warmupEnd - warmupStart).count();

    logInfo("run batch=" + std::to_string(batchSize) + " run=" + std::to_string(runIndex) +
            " initMs=" + fmtMs(initMs) + " warmupMs=" + fmtMs(warmupMs));

    BoundedQueue<GpuFrame> gpuFrameQueue(32, "gpuFrameQueue", config.debug);
    BoundedQueue<BatchResult> batchResultQueue(8, "batchResultQueue", config.debug);

    GpuMonitor monitor(config.debug);
    monitor.start();

    // 计时口径（代码审查 High1）：endToEndMs 只度量流水线段（解码开始 -> 最后真实帧后处理完成），
    // 不含 init/warmup，保证 fps = frameCount / (endToEndMs/1000) 反映纯处理吞吐。
    auto pipelineStart = std::chrono::steady_clock::now();
    std::thread decodeTd(decodeThread, std::ref(state), std::ref(gpuFrameQueue), sharedHwCtx);
    std::thread inferTd(inferThread, std::ref(state), std::ref(gpuFrameQueue),
                        std::ref(batchResultQueue), std::ref(runner), sharedHwCtx);
    std::thread postTd(postProcessThread, std::ref(state), std::ref(batchResultQueue));

    decodeTd.join();
    inferTd.join();
    postTd.join();
    auto pipelineEnd = std::chrono::steady_clock::now();

    monitor.stop();
    GpuMetricsSummary gpu = monitor.summary();
    double endToEndMs = std::chrono::duration<double, std::milli>(pipelineEnd - pipelineStart).count();
    logDebug("pipelineStart/pipelineEnd timing batch=" + std::to_string(batchSize) +
             " run=" + std::to_string(runIndex) +
             " initMs=" + fmtMs(initMs) +
             " warmupMs=" + fmtMs(warmupMs) +
             " endToEndMs=" + fmtMs(endToEndMs));

    if (state.pendingException) {
        std::rethrow_exception(state.pendingException);
    }

    RunMetrics metrics;
    metrics.batchSize = batchSize;
    metrics.runIndex = runIndex;
    metrics.frameCount = state.frameCount;
    metrics.batchCount = state.batchCount;
    metrics.initMs = initMs;
    metrics.warmupMs = warmupMs;
    metrics.endToEndMs = endToEndMs;
    metrics.decodeMs = state.decodeMs;
    metrics.preprocessMs = state.preprocessMs;
    metrics.inferenceMs = state.inferenceMs;
    metrics.outputCopyMs = state.outputCopyMs;
    metrics.postprocessMs = state.postprocessMs;
    metrics.gpu = gpu;
    metrics.detectionCount = state.detectionCount;
    metrics.errorFrameCount = state.errorFrameCount;
    finalizeRunMetrics(metrics);

    logInfo("run done batch=" + std::to_string(batchSize) + " run=" + std::to_string(runIndex) +
            " frameCount=" + std::to_string(metrics.frameCount) +
            " batchCount=" + std::to_string(metrics.batchCount) +
            " endToEndMs=" + fmtMs(metrics.endToEndMs) +
            " fps=" + fmtMs(metrics.fps) +
            " gpuSampleCount=" + std::to_string(gpu.sampleCount) +
            " detections=" + std::to_string(metrics.detectionCount));
    return {metrics, std::move(state.detections)};
}

} // namespace

PerformanceTestResult runPerformanceTest(const PerfTestConfig& config, const ModelMetadata& metadata) {
    checkCuda(cudaSetDevice(0), "cudaSetDevice(0) at start of runPerformanceTest");
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize at start of runPerformanceTest");

    // 创建一个共享的 FFmpeg CUDA hw device context，并将其 CUcontext 设为当前：
    // 这样 NVDEC 输出帧、CUDA 预处理 kernel、TensorRT runtime 都处于同一 CUDA context。
    AVBufferRef* sharedHwCtx = nullptr;
    int ffErr = av_hwdevice_ctx_create(&sharedHwCtx, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0);
    if (ffErr < 0 || !sharedHwCtx) {
        throw std::runtime_error("Failed to create shared FFmpeg CUDA hw device context: " + std::to_string(ffErr));
    }
    AVHWDeviceContext* devCtx = reinterpret_cast<AVHWDeviceContext*>(sharedHwCtx->data);
    AVCUDADeviceContext* cudaDevCtx = reinterpret_cast<AVCUDADeviceContext*>(devCtx->hwctx);
    CUresult rc = cuCtxSetCurrent(cudaDevCtx->cuda_ctx);
    if (rc != CUDA_SUCCESS) {
        av_buffer_unref(&sharedHwCtx);
        throw std::runtime_error("cuCtxSetCurrent(shared cuda ctx) failed: " + std::to_string(rc));
    }
    logInfo("shared CUDA hw device context created and set current");

    PerformanceTestResult result;
    result.environment = collectEnvironment();

    std::string manifestPath = config.engineDir + "/engineManifest.json";
    result.manifest = loadEngineManifest(manifestPath);
    // 正式运行前校验全部 batch engine 存在，避免跑一半失败
    validateEngineManifest(result.manifest, metadata, config.batchMin, config.batchMax);

    if (config.debug) {
        for (int b = config.batchMin; b <= config.batchMax; ++b) {
            std::string ep = enginePathForBatch(result.manifest, b);
            std::filesystem::path p(ep);
            logDebug("engine batch=" + std::to_string(b) + " path=" + ep +
                     " exists=" + (std::filesystem::exists(p) ? "true" : "false"));
        }
    }

    logInfo("pipeline environment: GPU=" + result.environment.gpuName +
            " driver=" + result.environment.driverVersion +
            " cuda=" + result.environment.cudaRuntimeVersion +
            " trt=" + result.environment.tensorRtVersion +
            " ffmpeg=" + result.environment.ffmpegVersion +
            " opencv=" + result.environment.opencvVersion);

    for (int batch = config.batchMin; batch <= config.batchMax; ++batch) {
        for (int run = 0; run < config.runs; ++run) {
            RunOutcome outcome = runOnce(batch, run, config, metadata, result.manifest, sharedHwCtx);
            result.runs.push_back(outcome.metrics);
            // 代码审查 Medium8：sanityDetections 取"第一个产生检测的 run"的前 10 个检测，
            // 作为抽样 sanity（通常为 batch1 run0）。语义：代表性抽样，非全局前 10。
            if (result.sanityDetections.empty() && !outcome.detections.empty()) {
                result.sanityDetections = std::move(outcome.detections);
                logDebug("sanityDetections taken from batch=" + std::to_string(batch) +
                         " run=" + std::to_string(run) +
                         " count=" + std::to_string(result.sanityDetections.size()));
            }
        }
    }

    av_buffer_unref(&sharedHwCtx);
    return result;
}
