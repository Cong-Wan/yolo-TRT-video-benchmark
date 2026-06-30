/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: perfTest CLI 入口。负责参数解析、依赖自检与运行模式判定；
              解码/推理/后处理/流水线由后续 Task 接入。
    1.1: postOnly 自检适配 postProcessor process 新签名。
*/

#include "appConfig.h"
#include "boundedQueue.h"
#include "gpuMonitor.h"
#include "gpuPreprocess.h"
#include "inferRunner.h"
#include "jsonUtils.h"
#include "logger.h"
#include "metadata.h"
#include "metrics.h"
#include "perfPipeline.h"
#include "postProcessor.h"
#include "reportWriter.h"
#include "videoDecoder.h"

#include <atomic>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

// GPU 预处理独立自检：验证 letterbox 参数计算（不依赖 videoDecoder）。
void gpuPreprocessSelfCheck() {
    LetterboxParams p = computeLetterboxParams(2560, 1440, modelInputWidth, modelInputHeight);
    logDebug("computeLetterboxParams(2560,1440,640,640)=scale=" + std::to_string(p.scale) +
             ",resizedWidth=" + std::to_string(p.resizedWidth) +
             ",resizedHeight=" + std::to_string(p.resizedHeight) +
             ",padX=" + std::to_string(p.padX) +
             ",padY=" + std::to_string(p.padY));
    if (p.scale != 0.25f || p.resizedWidth != 640 || p.resizedHeight != 360 || p.padX != 0 || p.padY != 140) {
        throw std::runtime_error("GPU preprocess letterbox self check failed");
    }
    logInfo("GPU preprocess letterbox self check passed");
}

} // namespace

namespace {

void logArgv(int argc, char** argv) {
    for (int i = 0; i < argc; ++i) {
        logDebug("argv[" + std::to_string(i) + "]=" + std::string(argv[i]));
    }
}

void logPerfTestConfig(const PerfTestConfig& config) {
    logDebug("video=" + config.video);
    logDebug("engineDir=" + config.engineDir);
    logDebug("metadata=" + config.metadata);
    logDebug("batchMin=" + std::to_string(config.batchMin));
    logDebug("batchMax=" + std::to_string(config.batchMax));
    logDebug("runs=" + std::to_string(config.runs));
    logDebug("maxFrames=" + std::to_string(config.maxFrames));
    logDebug("warmupBatches=" + std::to_string(config.warmupBatches));
    logDebug("confThreshold=" + std::to_string(config.confThreshold));
    logDebug("nmsIouThreshold=" + std::to_string(config.nmsIouThreshold));
    logDebug("maxDetections=" + std::to_string(config.maxDetections));
    logDebug("reportDir=" + config.reportDir);
    logDebug("decodeOnly=" + std::string(config.decodeOnly ? "true" : "false"));
    logDebug("inferOnly=" + std::string(config.inferOnly ? "true" : "false"));
    logDebug("postOnly=" + std::string(config.postOnly ? "true" : "false"));
    logDebug("selfCheck=" + std::string(config.selfCheck ? "true" : "false"));
    logDebug("debug=" + std::string(config.debug ? "true" : "false"));
}

// 有界队列自检：单线程基础行为 + 多线程不竞锁/不死锁。
void boundedQueueSelfCheck() {
    BoundedQueue<int> q(4, "selfCheckQueue", isDebugEnabled());
    q.push(1);
    q.push(2);
    int v = 0;
    if (!q.pop(v) || v != 1) {
        throw std::runtime_error("BoundedQueue pop order failed");
    }
    q.close();
    if (!q.pop(v) || v != 2) {
        throw std::runtime_error("BoundedQueue drain after close failed");
    }
    if (q.pop(v)) {
        throw std::runtime_error("BoundedQueue pop should return false after close+drain");
    }
    bool threw = false;
    try {
        q.push(3);
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error("BoundedQueue push after close should throw");
    }

    // 多线程：1 生产者 + 2 消费者，验证不竞锁、不死锁、计数一致。
    BoundedQueue<int> mq(8, "mtQueue", isDebugEnabled());
    const int total = 2000;
    std::atomic<int> consumed{0};
    auto consumer = [&]() {
        int val;
        while (mq.pop(val)) {
            consumed.fetch_add(1);
        }
    };
    std::vector<std::thread> consumers;
    for (int i = 0; i < 2; ++i) {
        consumers.emplace_back(consumer);
    }
    for (int i = 0; i < total; ++i) {
        mq.push(i);
    }
    mq.close();
    for (auto& t : consumers) {
        t.join();
    }
    if (consumed.load() != total) {
        throw std::runtime_error("BoundedQueue multi-thread count mismatch: got " +
                                 std::to_string(consumed.load()) + " expected " + std::to_string(total));
    }
    logInfo("BoundedQueue self check passed");
}

// 构造一个内置 sample output，验证后处理解析、class-aware NMS 与坐标 clamp。
void postProcessorSelfCheck(const ModelMetadata& metadata) {
    BatchResult sample;
    sample.batchId = 0;
    sample.realFrameCount = 1;
    sample.frameIds = {42};
    LetterboxParams lb = computeLetterboxParams(2560, 1440, metadata.inputWidth, metadata.inputHeight);
    sample.letterboxParams = {lb};

    const int anchors = modelAnchorCount;
    const int channels = modelOutputChannels;
    sample.hostOutput.assign(static_cast<size_t>(channels) * anchors, 0.0f);

    auto setBox = [&](int anchor, float cx, float cy, float w, float h,
                      std::vector<float> classScores) {
        sample.hostOutput[0 * anchors + anchor] = cx;
        sample.hostOutput[1 * anchors + anchor] = cy;
        sample.hostOutput[2 * anchors + anchor] = w;
        sample.hostOutput[3 * anchors + anchor] = h;
        for (size_t c = 0; c < classScores.size() && c < static_cast<size_t>(modelClassCount); ++c) {
            sample.hostOutput[(4 + c) * anchors + anchor] = classScores[c];
        }
    };

    // A: class 0, conf 0.9，letterbox 中心区域
    setBox(0, 320.0f, 320.0f, 80.0f, 80.0f, {0.9f, 0.1f, 0.1f});
    // B: class 0, conf 0.8，与 A 几乎重合（高 IoU）-> 被 A 抑制
    setBox(1, 321.0f, 321.0f, 80.0f, 80.0f, {0.8f, 0.1f, 0.1f});
    // C: class 1, conf 0.7，与 A 同位置 -> class-aware 保留
    setBox(2, 320.0f, 320.0f, 80.0f, 80.0f, {0.1f, 0.7f, 0.1f});
    // D: class 0, conf 0.6，宽框超出原始宽度 -> clamp 测试
    setBox(3, 640.0f, 320.0f, 200.0f, 80.0f, {0.6f, 0.1f, 0.1f});

    PostProcessOptions opts;
    opts.confThreshold = 0.25f;
    opts.nmsIouThreshold = 0.45f;
    opts.maxDetections = 300;
    opts.debug = isDebugEnabled();
    PostProcessor pp(opts, metadata);
    int sampleErrors = 0;
    std::vector<Detection> dets = pp.process(sample, sampleErrors);
    if (sampleErrors != 0) {
        throw std::runtime_error("postProcessorSelfCheck expected 0 error frames, got " + std::to_string(sampleErrors));
    }

    // 期望：class 0 保留 A、D（B 被 A 抑制）；class 1 保留 C。共 3 个。
    int class0 = 0;
    int class1 = 0;
    float dX2 = -1.0f;
    for (const auto& d : dets) {
        if (d.classId == 0) {
            ++class0;
            if (std::abs(d.confidence - 0.6f) < 1e-3f) {
                dX2 = d.x2;
            }
        } else if (d.classId == 1) {
            ++class1;
        }
    }
    if (class0 != 2) {
        throw std::runtime_error("class-aware nms failed: expected 2 class0 detections, got " +
                                 std::to_string(class0));
    }
    if (class1 != 1) {
        throw std::runtime_error("class-aware nms failed: expected 1 class1 detection, got " +
                                 std::to_string(class1));
    }
    // D 的 x2 在 letterbox 坐标 = 640 + 100 = 740 -> 原始坐标 740/0.25 = 2960 -> clamp 到 2560
    if (std::abs(dX2 - 2560.0f) > 1e-2f) {
        throw std::runtime_error("coordinate clamp failed: expected x2=2560, got " + std::to_string(dX2));
    }
    logInfo("class-aware nms passed");
    logInfo("coordinate clamp passed");
    logInfo("postprocess self check passed");
}

// NVML 采样自检：init -> 采样一小段 -> summary -> shutdown。
void gpuMonitorSelfCheck() {
    GpuMonitor monitor(isDebugEnabled());
    monitor.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    monitor.stop();
    GpuMetricsSummary s = monitor.summary();
    logInfo("NVML self check sampleCount=" + std::to_string(s.sampleCount) +
            " avgGpuUtil=" + std::to_string(s.avgGpuUtil) +
            " maxMemUsedMb=" + std::to_string(s.maxMemUsedMb));
    if (s.sampleCount <= 0) {
        throw std::runtime_error("NVML sample count is 0");
    }
    logInfo("NVML self check passed");
}

// report writer 自检：用 sample metrics 写出 CSV 与 Markdown，验证 header 与章节。
void reportWriterSelfCheck(const ModelMetadata& metadata, const std::string& reportDir) {
    RunMetrics sample;
    sample.batchSize = 1;
    sample.runIndex = 0;
    sample.frameCount = 100;
    sample.batchCount = 100;
    sample.initMs = 123.4;
    sample.warmupMs = 56.7;
    sample.endToEndMs = 1000.0;
    sample.decodeMs = 200.0;
    sample.preprocessMs = 50.0;
    sample.inferenceMs = 400.0;
    sample.outputCopyMs = 10.0;
    sample.postprocessMs = 30.0;
    sample.gpu.avgGpuUtil = 60.0;
    sample.gpu.maxGpuUtil = 80.0;
    sample.gpu.avgMemUsedMb = 1024.0;
    sample.gpu.maxMemUsedMb = 1100.0;
    sample.gpu.avgPowerW = 200.0;
    sample.gpu.maxPowerW = 250.0;
    sample.gpu.avgTempC = 50.0;
    sample.gpu.maxTempC = 60.0;
    sample.gpu.sampleCount = 100;
    sample.detectionCount = 5;
    sample.errorFrameCount = 0;
    finalizeRunMetrics(sample);

    std::vector<Detection> sanity;
    Detection d{};
    d.frameId = 0; d.classId = 1; d.confidence = 0.9f; d.x1 = 10; d.y1 = 20; d.x2 = 100; d.y2 = 200;
    sanity.push_back(d);

    EngineManifest manifest;
    manifest.inputName = metadata.inputName;
    manifest.outputName = metadata.outputName;
    manifest.inputWidth = metadata.inputWidth;
    manifest.inputHeight = metadata.inputHeight;
    EngineManifestEntry e;
    e.batchSize = 1; e.enginePath = "engines/batch1.int8.engine";
    e.inputShape = {1, 3, 640, 640}; e.outputShape = {1, 7, 8400};
    manifest.engines.push_back(e);

    ReportContext context;
    context.videoPath = paths::testVideo;
    context.calibrationDir = paths::calibrationDir;
    context.batchMin = 1; context.batchMax = 1; context.runs = 1;
    context.maxFrames = 100; context.warmupBatches = 10;
    context.confThreshold = 0.25f; context.nmsIouThreshold = 0.45f; context.maxDetections = 300;
    context.environment.gpuName = "NVIDIA GeForce RTX 3090";

    ReportWriter writer(reportDir, isDebugEnabled());
    writer.writeCsv({sample});
    writer.writeMarkdown({sample}, metadata, manifest, sanity, context);
    logInfo("report writer self check passed");
}

} // namespace

int main(int argc, char** argv) {
    PerfTestConfig config;
    try {
        config = parsePerfTestArgs(argc, argv);
    } catch (const std::exception& e) {
        initLogger(false);
        logError(std::string("Argument parsing failed: ") + e.what());
        printPerfTestUsage();
        return 2;
    }

    initLogger(config.debug);

    if (config.help) {
        printPerfTestUsage();
        return 0;
    }

    logArgv(argc, argv);
    logPerfTestConfig(config);

    try {
        logDebug("resolved mode: " + perfTestModeName(config));
        validatePerfTestConfig(config);

        if (config.selfCheck) {
            runDependencySelfCheck();
            gpuPreprocessSelfCheck();
            boundedQueueSelfCheck();
            gpuMonitorSelfCheck();
            if (!config.metadata.empty()) {
                ModelMetadata metadata = loadModelMetadata(config.metadata);
                validateModelMetadata(metadata);
                reportWriterSelfCheck(metadata, config.reportDir);
            }
            logInfo("Self check passed");
            return 0;
        }

        if (config.decodeOnly) {
            if (!config.metadata.empty()) {
                ModelMetadata metadata = loadModelMetadata(config.metadata);
                validateModelMetadata(metadata);
            }
            VideoDecoder decoder(config.video, config.maxFrames, config.debug);
            decoder.open();
            int64_t decoded = 0;
            GpuFrame gpuFrame;
            while (decoder.readFrame(gpuFrame)) {
                ++decoded;
                if (config.maxFrames > 0 && decoded >= config.maxFrames) {
                    break;
                }
            }
            logInfo("decodeOnly finished: decodedFrames=" + std::to_string(decoded) +
                    " width=" + std::to_string(decoder.width()) +
                    " height=" + std::to_string(decoder.height()) +
                    " fps=" + std::to_string(decoder.fps()));
            return 0;
        }

        if (config.inferOnly) {
            ModelMetadata metadata = loadModelMetadata(config.metadata);
            validateModelMetadata(metadata);
            std::string manifestPath = config.engineDir + "/engineManifest.json";
            EngineManifest manifest = loadEngineManifest(manifestPath);
            validateEngineManifest(manifest, metadata, config.batchMin, config.batchMax);
            for (int batch = config.batchMin; batch <= config.batchMax; ++batch) {
                std::string enginePath;
                for (const auto& e : manifest.engines) {
                    if (e.batchSize == batch) {
                        enginePath = e.enginePath;
                        break;
                    }
                }
                logInfo("inferOnly batch " + std::to_string(batch) + " engine=" + enginePath);
                InferRunner runner(enginePath, metadata, batch, config.debug);
                runner.load();
                runner.warmup(config.warmupBatches);
                BatchResult dummy = runner.inferDummyOnce();
                (void)dummy;
            }
            logInfo("inferOnly finished");
            return 0;
        }

        if (config.postOnly) {
            ModelMetadata metadata = loadModelMetadata(config.metadata);
            validateModelMetadata(metadata);
            postProcessorSelfCheck(metadata);
            logInfo("Self check passed");
            return 0;
        }

        // 正式 run
        ModelMetadata metadata = loadModelMetadata(config.metadata);
        validateModelMetadata(metadata);
        PerformanceTestResult result = runPerformanceTest(config, metadata);

        ReportContext context;
        context.videoPath = config.video;
        context.calibrationDir = paths::calibrationDir;
        context.batchMin = config.batchMin;
        context.batchMax = config.batchMax;
        context.runs = config.runs;
        context.maxFrames = config.maxFrames;
        context.warmupBatches = config.warmupBatches;
        context.confThreshold = config.confThreshold;
        context.nmsIouThreshold = config.nmsIouThreshold;
        context.maxDetections = config.maxDetections;
        context.environment = result.environment;

        ReportWriter writer(config.reportDir, config.debug);
        writer.writeCsv(result.runs);
        writer.writeMarkdown(result.runs, metadata, result.manifest, result.sanityDetections, context);
        logInfo("Performance test completed: " + std::to_string(result.runs.size()) +
                " run(s), report at " + config.reportDir);
        return 0;
    } catch (const std::exception& e) {
        logError(e.what());
        return 1;
    }
    return 0;
}
