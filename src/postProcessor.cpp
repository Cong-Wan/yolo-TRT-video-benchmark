/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: YOLOv8 后处理实现。output0 [B,7,8400] -> 候选框解析 -> 阈值过滤 ->
    坐标还原(cxcywh->xyxy, letterbox 反变换) -> clamp -> class-aware NMS -> 限数排序。
    1.1: NaN/Inf 帧统计。
*/

#include "postProcessor.h"

#include "logger.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

struct Candidate {
    int classId;
    float confidence;
    float x1;
    float y1;
    float x2;
    float y2;
};

float iou(const Candidate& a, const Candidate& b) {
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);
    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;
    float areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
    float areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
    float uni = areaA + areaB - inter;
    if (uni <= 0.0f) {
        return 0.0f;
    }
    return inter / uni;
}

} // namespace

PostProcessor::PostProcessor(PostProcessOptions options, ModelMetadata metadata)
    : options_(options), metadata_(std::move(metadata)) {
    if (options_.confThreshold <= 0.0f || options_.confThreshold >= 1.0f) {
        throw std::runtime_error("PostProcessor confThreshold out of (0,1)");
    }
    if (options_.nmsIouThreshold <= 0.0f || options_.nmsIouThreshold >= 1.0f) {
        throw std::runtime_error("PostProcessor nmsIouThreshold out of (0,1)");
    }
    if (options_.maxDetections < 1) {
        throw std::runtime_error("PostProcessor maxDetections must be >= 1");
    }
}

std::vector<Detection> PostProcessor::process(const BatchResult& result, int& errorFrameCount) {
    std::vector<Detection> allDetections;
    errorFrameCount = 0;
    if (result.realFrameCount <= 0) {
        return allDetections;
    }

    const int anchors = modelAnchorCount;
    const int channels = modelOutputChannels; // 7
    const size_t perFrame = static_cast<size_t>(channels) * anchors;
    const float* base = result.hostOutput.data();
    size_t available = result.hostOutput.size();

    logDebug("postprocess batch " + std::to_string(result.batchId) +
             " realFrameCount=" + std::to_string(result.realFrameCount));

    for (int b = 0; b < result.realFrameCount; ++b) {
        if (result.letterboxParams.size() <= static_cast<size_t>(b)) {
            throw std::runtime_error("BatchResult missing letterbox params for frame " + std::to_string(b));
        }
        const LetterboxParams& lb = result.letterboxParams[b];
        if (static_cast<size_t>(b) * perFrame + perFrame > available) {
            throw std::runtime_error("BatchResult hostOutput too small for frame " + std::to_string(b));
        }
        const float* frameOut = base + b * perFrame;

        // 逐帧 NaN/Inf 检查：命中则计为错误帧并跳过该帧检测
        bool frameBad = false;
        for (size_t k = 0; k < perFrame; ++k) {
            float v = frameOut[k];
            if (!std::isfinite(v)) {
                frameBad = true;
                break;
            }
        }
        if (frameBad) {
            ++errorFrameCount;
            int64_t frameId = (static_cast<size_t>(b) < result.frameIds.size()) ? result.frameIds[b] : b;
            logWarn("frame " + std::to_string(frameId) + " output contains NaN/Inf, skipped");
            continue;
        }

        std::vector<Candidate> candidates;
        for (int a = 0; a < anchors; ++a) {
            float cx = frameOut[0 * anchors + a];
            float cy = frameOut[1 * anchors + a];
            float w = frameOut[2 * anchors + a];
            float h = frameOut[3 * anchors + a];

            float bestScore = -1.0f;
            int bestClass = -1;
            for (int c = 0; c < modelClassCount; ++c) {
                float score = frameOut[(4 + c) * anchors + a];
                if (score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }
            if (bestClass < 0 || bestScore < options_.confThreshold) {
                continue;
            }

            float x1L = cx - w / 2.0f;
            float y1L = cy - h / 2.0f;
            float x2L = cx + w / 2.0f;
            float y2L = cy + h / 2.0f;
            float x1 = (x1L - lb.padX) / lb.scale;
            float y1 = (y1L - lb.padY) / lb.scale;
            float x2 = (x2L - lb.padX) / lb.scale;
            float y2 = (y2L - lb.padY) / lb.scale;
            x1 = std::max(0.0f, std::min(x1, static_cast<float>(lb.originalWidth)));
            y1 = std::max(0.0f, std::min(y1, static_cast<float>(lb.originalHeight)));
            x2 = std::max(0.0f, std::min(x2, static_cast<float>(lb.originalWidth)));
            y2 = std::max(0.0f, std::min(y2, static_cast<float>(lb.originalHeight)));

            candidates.push_back({bestClass, bestScore, x1, y1, x2, y2});
        }
        logDebug("frame[" + std::to_string(b) + "] candidates=" + std::to_string(candidates.size()));

        // class-aware NMS
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& l, const Candidate& r) { return l.confidence > r.confidence; });
        std::vector<char> suppressed(candidates.size(), 0);
        std::vector<Candidate> kept;
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (suppressed[i]) {
                continue;
            }
            kept.push_back(candidates[i]);
            for (size_t j = i + 1; j < candidates.size(); ++j) {
                if (suppressed[j] || candidates[j].classId != candidates[i].classId) {
                    continue;
                }
                if (iou(candidates[i], candidates[j]) > options_.nmsIouThreshold) {
                    suppressed[j] = 1;
                }
            }
        }
        logDebug("frame[" + std::to_string(b) + "] afterNms=" + std::to_string(kept.size()));

        int64_t frameId = (static_cast<size_t>(b) < result.frameIds.size()) ? result.frameIds[b] : b;
        for (const auto& c : kept) {
            Detection d;
            d.frameId = frameId;
            d.classId = c.classId;
            d.confidence = c.confidence;
            d.x1 = c.x1;
            d.y1 = c.y1;
            d.x2 = c.x2;
            d.y2 = c.y2;
            allDetections.push_back(d);
        }
    }

    // 全局按 confidence 降序，限制 maxDetections
    std::sort(allDetections.begin(), allDetections.end(),
              [](const Detection& l, const Detection& r) { return l.confidence > r.confidence; });
    if (static_cast<int>(allDetections.size()) > options_.maxDetections) {
        allDetections.resize(options_.maxDetections);
    }

    int preview = static_cast<int>(std::min<size_t>(5, allDetections.size()));
    for (int i = 0; i < preview; ++i) {
        const Detection& d = allDetections[i];
        logDebug("detection[" + std::to_string(i) + "] frame=" + std::to_string(d.frameId) +
                 " class=" + std::to_string(d.classId) + " conf=" + std::to_string(d.confidence) +
                 " xyxy=(" + std::to_string(d.x1) + "," + std::to_string(d.y1) + "," +
                 std::to_string(d.x2) + "," + std::to_string(d.y2) + ")");
    }

    return allDetections;
}
