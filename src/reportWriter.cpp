/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: Markdown 与 CSV 报告写出实现。CSV header 与 recipe 完全一致；
    Markdown 包含测试环境/模型与数据/测试方法/总览/明细/sanity check/结论。
    1.1: 总览/结论汇总指标合并计算。
*/

#include "reportWriter.h"

#include "logger.h"
#include "metadata.h"
#include "metrics.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

const char* kCsvHeader =
    "batchSize,runIndex,frameCount,batchCount,"
    "initMs,warmupMs,endToEndMs,fps,avgLatencyMsPerFrame,avgInferenceMsPerBatch,"
    "decodeMs,preprocessMs,inferenceMs,outputCopyMs,postprocessMs,"
    "avgGpuUtil,maxGpuUtil,avgMemUtil,maxMemUtil,"
    "avgMemUsedMb,maxMemUsedMb,avgPowerW,maxPowerW,avgTempC,maxTempC,"
    "detectionCount,errorFrameCount";

std::string fmt(double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6) << v;
    return os.str();
}

} // namespace

ReportWriter::ReportWriter(std::string reportDir, bool debug)
    : reportDir_(std::move(reportDir)), debug_(debug) {
    std::filesystem::create_directories(reportDir_);
}

void ReportWriter::writeCsv(const std::vector<RunMetrics>& runs) {
    std::string path = reportDir_ + "/metrics.csv";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to write CSV: " + path);
    }
    out << kCsvHeader << "\n";
    for (const auto& r : runs) {
        out << r.batchSize << "," << r.runIndex << "," << r.frameCount << "," << r.batchCount << ","
            << fmt(r.initMs) << "," << fmt(r.warmupMs) << "," << fmt(r.endToEndMs) << ","
            << fmt(r.fps) << "," << fmt(r.avgLatencyMsPerFrame) << "," << fmt(r.avgInferenceMsPerBatch) << ","
            << fmt(r.decodeMs) << "," << fmt(r.preprocessMs) << "," << fmt(r.inferenceMs) << ","
            << fmt(r.outputCopyMs) << "," << fmt(r.postprocessMs) << ","
            << fmt(r.gpu.avgGpuUtil) << "," << fmt(r.gpu.maxGpuUtil) << ","
            << fmt(r.gpu.avgMemUtil) << "," << fmt(r.gpu.maxMemUtil) << ","
            << fmt(r.gpu.avgMemUsedMb) << "," << fmt(r.gpu.maxMemUsedMb) << ","
            << fmt(r.gpu.avgPowerW) << "," << fmt(r.gpu.maxPowerW) << ","
            << fmt(r.gpu.avgTempC) << "," << fmt(r.gpu.maxTempC) << ","
            << r.detectionCount << "," << r.errorFrameCount << "\n";
    }
    logDebug("CSV written: " + path + " rows=" + std::to_string(runs.size()));
}

void ReportWriter::writeMarkdown(const std::vector<RunMetrics>& runs,
                                 const ModelMetadata& metadata,
                                 const EngineManifest& manifest,
                                 const std::vector<Detection>& sanityDetections,
                                 const ReportContext& context) {
    std::string path = reportDir_ + "/performanceReport.md";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to write Markdown: " + path);
    }

    out << "# RTX 3090 YOLOv8 TensorRT INT8 Batch Performance Report\n\n";

    out << "## 测试环境\n\n";
    out << "| 项目 | 值 |\n|---|---|\n";
    out << "| GPU | " << context.environment.gpuName << " |\n";
    out << "| Driver | " << context.environment.driverVersion << " |\n";
    out << "| CUDA Runtime | " << context.environment.cudaRuntimeVersion << " |\n";
    out << "| TensorRT | " << context.environment.tensorRtVersion << " |\n";
    out << "| FFmpeg | " << context.environment.ffmpegVersion << " |\n";
    out << "| OpenCV | " << context.environment.opencvVersion << " |\n\n";

    out << "## 模型与数据\n\n";
    out << "| 项目 | 值 |\n|---|---|\n";
    out << "| 模型路径 | " << metadata.modelPath << " |\n";
    out << "| ONNX 路径 | " << metadata.onnxPath << " |\n";
    out << "| 模型 SHA256 | " << metadata.modelSha256 << " |\n";
    out << "| 输入尺寸 | " << metadata.inputWidth << "x" << metadata.inputHeight << " |\n";
    out << "| 输入布局 | " << metadata.inputLayout << " |\n";
    out << "| 输出 | " << metadata.outputName << " [B,7,8400] |\n";
    out << "| 类别名 | ";
    for (size_t i = 0; i < metadata.classNames.size(); ++i) {
        out << (i ? ", " : "") << metadata.classNames[i];
    }
    out << " |\n";
    out << "| 测试视频 | " << context.videoPath << " |\n";
    out << "| 标定目录 | " << context.calibrationDir << " |\n";
    out << "| Engine 数量 | " << manifest.engines.size() << " |\n\n";

    out << "## 测试方法\n\n";
    out << "- batch 范围: " << context.batchMin << "-" << context.batchMax << "\n";
    out << "- 每个 batch 正式 run 次数: " << context.runs << "\n";
    out << "- maxFrames: " << context.maxFrames << " (0 表示完整视频)\n";
    out << "- warmupBatches: " << context.warmupBatches << "\n";
    out << "- 后处理阈值: confThreshold=" << context.confThreshold
        << ", nmsIouThreshold=" << context.nmsIouThreshold
        << ", maxDetections=" << context.maxDetections << "\n";
    out << "- 运行时: 1 解码线程 + 1 推理线程 + 1 后处理线程 + 1 NVML 采样线程\n";
    out << "- 计时边界: 阶段累计耗时用于瓶颈定位，不可直接相加为 endToEndMs；fps 与 endToEndMs 用于整体吞吐判断\n\n";

    auto grouped = groupByBatch(runs);

    struct BatchSummary {
        int batch = 0;
        size_t runs = 0;
        double avgFps = 0.0;
        double minFps = 1e18;
        double maxFps = -1e18;
        double avgEndToEndMs = 0.0;
        double avgInferPerBatch = 0.0;
        double avgGpuUtil = 0.0;
        double maxMemUsedMb = 0.0;
        double avgLatency = 0.0;
    };

    std::vector<BatchSummary> summaries;
    for (const auto& [batch, list] : grouped) {
        BatchSummary bs;
        bs.batch = batch;
        bs.runs = list.size();
        for (const auto& r : list) {
            bs.avgFps += r.fps;
            bs.avgEndToEndMs += r.endToEndMs;
            bs.avgInferPerBatch += r.avgInferenceMsPerBatch;
            bs.avgGpuUtil += r.gpu.avgGpuUtil;
            bs.avgLatency += r.avgLatencyMsPerFrame;
            bs.minFps = std::min(bs.minFps, r.fps);
            bs.maxFps = std::max(bs.maxFps, r.fps);
            bs.maxMemUsedMb = std::max(bs.maxMemUsedMb, r.gpu.maxMemUsedMb);
        }
        if (!list.empty()) {
            bs.avgFps /= list.size();
            bs.avgEndToEndMs /= list.size();
            bs.avgInferPerBatch /= list.size();
            bs.avgGpuUtil /= list.size();
            bs.avgLatency /= list.size();
        }
        summaries.push_back(bs);
    }

    out << "## 总览表\n\n";
    out << "| batch | runs | avg fps | min fps | max fps | avg endToEndMs | avg inferMs/batch | avg GPU util | max memUsedMb |\n";
    out << "|---|---|---|---|---|---|---|---|---|\n";
    for (const auto& bs : summaries) {
        out << "| " << bs.batch << " | " << bs.runs << " | " << fmt(bs.avgFps)
            << " | " << fmt(bs.minFps) << " | " << fmt(bs.maxFps) << " | "
            << fmt(bs.avgEndToEndMs) << " | " << fmt(bs.avgInferPerBatch) << " | "
            << fmt(bs.avgGpuUtil) << " | " << fmt(bs.maxMemUsedMb) << " |\n";
    }
    out << "\n";

    out << "## 分 batch 详细结果\n\n";
    for (const auto& r : runs) {
        out << "### batch " << r.batchSize << " run " << r.runIndex << "\n\n";
        out << "| 指标 | 值 |\n|---|---|\n";
        out << "| frameCount | " << r.frameCount << " |\n";
        out << "| batchCount | " << r.batchCount << " |\n";
        out << "| initMs | " << fmt(r.initMs) << " |\n";
        out << "| warmupMs | " << fmt(r.warmupMs) << " |\n";
        out << "| endToEndMs | " << fmt(r.endToEndMs) << " |\n";
        out << "| fps | " << fmt(r.fps) << " |\n";
        out << "| avgLatencyMsPerFrame | " << fmt(r.avgLatencyMsPerFrame) << " |\n";
        out << "| avgInferenceMsPerBatch | " << fmt(r.avgInferenceMsPerBatch) << " |\n";
        out << "| decodeMs | " << fmt(r.decodeMs) << " |\n";
        out << "| preprocessMs | " << fmt(r.preprocessMs) << " |\n";
        out << "| inferenceMs | " << fmt(r.inferenceMs) << " |\n";
        out << "| outputCopyMs | " << fmt(r.outputCopyMs) << " |\n";
        out << "| postprocessMs | " << fmt(r.postprocessMs) << " |\n";
        out << "| avgGpuUtil | " << fmt(r.gpu.avgGpuUtil) << " |\n";
        out << "| maxGpuUtil | " << fmt(r.gpu.maxGpuUtil) << " |\n";
        out << "| avgMemUsedMb | " << fmt(r.gpu.avgMemUsedMb) << " |\n";
        out << "| maxMemUsedMb | " << fmt(r.gpu.maxMemUsedMb) << " |\n";
        out << "| avgPowerW | " << fmt(r.gpu.avgPowerW) << " |\n";
        out << "| maxPowerW | " << fmt(r.gpu.maxPowerW) << " |\n";
        out << "| avgTempC | " << fmt(r.gpu.avgTempC) << " |\n";
        out << "| maxTempC | " << fmt(r.gpu.maxTempC) << " |\n";
        out << "| detectionCount | " << r.detectionCount << " |\n";
        out << "| errorFrameCount | " << r.errorFrameCount << " |\n\n";
    }

    out << "## 检测结果 sanity check\n\n";
    out << "前 10 个检测（frameId, classId, confidence, x1, y1, x2, y2）：\n\n";
    out << "| frameId | classId | confidence | x1 | y1 | x2 | y2 |\n|---|---|---|---|---|---|---|\n";
    size_t show = std::min<size_t>(10, sanityDetections.size());
    for (size_t i = 0; i < show; ++i) {
        const Detection& d = sanityDetections[i];
        out << "| " << d.frameId << " | " << d.classId << " | " << fmt(d.confidence) << " | "
            << fmt(d.x1) << " | " << fmt(d.y1) << " | " << fmt(d.x2) << " | " << fmt(d.y2) << " |\n";
    }
    out << "\n";

    out << "## 结论\n\n";
    if (!summaries.empty()) {
        const BatchSummary* bestFps = &summaries[0];
        const BatchSummary* bestLatency = &summaries[0];
        const BatchSummary* bestGpu = &summaries[0];
        for (const auto& bs : summaries) {
            if (bs.avgFps > bestFps->avgFps) bestFps = &bs;
            if (bs.avgLatency < bestLatency->avgLatency) bestLatency = &bs;
            if (bs.avgGpuUtil > bestGpu->avgGpuUtil) bestGpu = &bs;
        }
        out << "- 最高 avg fps 的 batch: " << bestFps->batch << " (" << fmt(bestFps->avgFps) << " fps)\n";
        out << "- 最低 avg latency 的 batch: " << bestLatency->batch << " (" << fmt(bestLatency->avgLatency) << " ms/frame)\n";
        out << "- GPU util 最高的 batch: " << bestGpu->batch << " (" << fmt(bestGpu->avgGpuUtil) << "%)\n";
    }
    out << "- 说明：阶段累计耗时（decode/preprocess/inference/outputCopy/postprocess）为并行流水线各阶段独立计时，"
        << "不可相加为 endToEndMs。\n";

    logDebug("Markdown written: " + path + " batchCount=" + std::to_string(grouped.size()));
}
