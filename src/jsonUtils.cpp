/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: JSON 读写与校验实现。基于 nlohmann/json。
*/

#include "jsonUtils.h"

#include "logger.h"
#include "metadata.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace {

void requireField(const nlohmann::json& obj, const std::string& key) {
    if (!obj.contains(key)) {
        throw std::runtime_error("Metadata missing field: " + key);
    }
}

} // namespace

ModelMetadata loadModelMetadata(const std::string& path) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Metadata file not found: " + path);
    }
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open metadata: " + path);
    }
    nlohmann::json obj;
    try {
        in >> obj;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to parse metadata JSON: ") + e.what());
    }

    ModelMetadata m;
    m.modelPath = obj.value("modelPath", "");
    m.onnxPath = obj.value("onnxPath", "");
    m.modelSha256 = obj.value("modelSha256", "");
    m.task = obj.value("task", "");
    m.inputWidth = obj.value("inputWidth", 0);
    m.inputHeight = obj.value("inputHeight", 0);
    m.inputName = obj.value("inputName", "");
    m.inputLayout = obj.value("inputLayout", "");
    m.outputName = obj.value("outputName", "");
    if (obj.contains("outputShapeFor640") && obj["outputShapeFor640"].is_array()) {
        auto arr = obj["outputShapeFor640"];
        if (arr.size() != 3) {
            throw std::runtime_error("outputShapeFor640 must have 3 elements");
        }
        for (size_t i = 0; i < 3; ++i) {
            m.outputShapeFor640[i] = arr[i].get<int>();
        }
    }
    m.boxLayout = obj.value("boxLayout", "");
    m.classCount = obj.value("classCount", 0);
    if (obj.contains("classNames") && obj["classNames"].is_array()) {
        for (const auto& name : obj["classNames"]) {
            m.classNames.push_back(name.get<std::string>());
        }
    }
    if (obj.contains("stride") && obj["stride"].is_array()) {
        for (const auto& s : obj["stride"]) {
            m.stride.push_back(s.get<int>());
        }
    }
    return m;
}

void validateModelMetadata(const ModelMetadata& m) {
    auto fail = [](const std::string& msg) { throw std::runtime_error("Metadata validation failed: " + msg); };

    if (m.task != "detect") {
        fail("task must be 'detect', got '" + m.task + "'");
    }
    if (m.inputWidth != modelInputWidth) {
        fail("inputWidth must be " + std::to_string(modelInputWidth));
    }
    if (m.inputHeight != modelInputHeight) {
        fail("inputHeight must be " + std::to_string(modelInputHeight));
    }
    if (m.inputName != "images") {
        fail("inputName must be 'images', got '" + m.inputName + "'");
    }
    if (m.outputName != "output0") {
        fail("outputName must be 'output0', got '" + m.outputName + "'");
    }
    if (m.outputShapeFor640 != std::array<int, 3>{1, modelOutputChannels, modelAnchorCount}) {
        fail("outputShapeFor640 must be [1, 7, 8400]");
    }
    if (m.boxLayout != "cxcywh") {
        fail("boxLayout must be 'cxcywh', got '" + m.boxLayout + "'");
    }
    if (m.classCount != modelClassCount) {
        fail("classCount must be " + std::to_string(modelClassCount));
    }
    const std::vector<std::string> expectedNames = {"fullBody", "head", "upperBody"};
    if (m.classNames != expectedNames) {
        fail("classNames must be [fullBody, head, upperBody]");
    }
    const std::vector<int> expectedStride = {8, 16, 32};
    if (m.stride != expectedStride) {
        fail("stride must be [8, 16, 32]");
    }

    logInfo("Model metadata validation passed");
    logDebug("modelPath=" + m.modelPath);
    logDebug("onnxPath=" + m.onnxPath);
    logDebug("modelSha256=" + m.modelSha256);
    logDebug("task=" + m.task);
    logDebug("inputWidth=" + std::to_string(m.inputWidth) + " inputHeight=" + std::to_string(m.inputHeight));
    logDebug("inputName=" + m.inputName + " inputLayout=" + m.inputLayout);
    logDebug("outputName=" + m.outputName + " boxLayout=" + m.boxLayout);
    logDebug("outputShapeFor640=[" + std::to_string(m.outputShapeFor640[0]) + "," +
             std::to_string(m.outputShapeFor640[1]) + "," + std::to_string(m.outputShapeFor640[2]) + "]");
    logDebug("classCount=" + std::to_string(m.classCount));
    std::string names;
    for (size_t i = 0; i < m.classNames.size(); ++i) {
        names += (i ? "," : "") + m.classNames[i];
    }
    logDebug("classNames=[" + names + "]");
    std::string stride;
    for (size_t i = 0; i < m.stride.size(); ++i) {
        stride += (i ? "," : "") + std::to_string(m.stride[i]);
    }
    logDebug("stride=[" + stride + "]");
}

void writeEngineManifest(const std::string& path, const EngineManifest& manifest) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    nlohmann::json obj;
    obj["modelPath"] = manifest.modelPath;
    obj["modelSha256"] = manifest.modelSha256;
    obj["onnxPath"] = manifest.onnxPath;
    obj["metadataPath"] = manifest.metadataPath;
    obj["inputName"] = manifest.inputName;
    obj["outputName"] = manifest.outputName;
    obj["inputWidth"] = manifest.inputWidth;
    obj["inputHeight"] = manifest.inputHeight;
    obj["inputLayout"] = manifest.inputLayout;
    obj["tensorRtVersion"] = manifest.tensorRtVersion;
    obj["cudaVersion"] = manifest.cudaVersion;
    obj["calibrationCachePath"] = manifest.calibrationCachePath;
    obj["buildTimeUtc"] = manifest.buildTimeUtc;
    nlohmann::json enginesArr = nlohmann::json::array();
    for (const auto& e : manifest.engines) {
        nlohmann::json entry;
        entry["batchSize"] = e.batchSize;
        entry["enginePath"] = e.enginePath;
        entry["inputShape"] = e.inputShape;
        entry["outputShape"] = e.outputShape;
        enginesArr.push_back(entry);
    }
    obj["engines"] = enginesArr;

    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open manifest for writing: " + path);
    }
    out << obj.dump(2) << std::endl;
}

EngineManifest loadEngineManifest(const std::string& path) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Engine manifest not found: " + path);
    }
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open manifest: " + path);
    }
    nlohmann::json obj;
    try {
        in >> obj;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to parse manifest JSON: ") + e.what());
    }

    EngineManifest m;
    m.modelPath = obj.value("modelPath", "");
    m.modelSha256 = obj.value("modelSha256", "");
    m.onnxPath = obj.value("onnxPath", "");
    m.metadataPath = obj.value("metadataPath", "");
    m.inputName = obj.value("inputName", "");
    m.outputName = obj.value("outputName", "");
    m.inputWidth = obj.value("inputWidth", 0);
    m.inputHeight = obj.value("inputHeight", 0);
    m.inputLayout = obj.value("inputLayout", "");
    m.tensorRtVersion = obj.value("tensorRtVersion", "");
    m.cudaVersion = obj.value("cudaVersion", "");
    m.calibrationCachePath = obj.value("calibrationCachePath", "");
    m.buildTimeUtc = obj.value("buildTimeUtc", "");
    if (obj.contains("engines") && obj["engines"].is_array()) {
        for (const auto& e : obj["engines"]) {
            EngineManifestEntry entry;
            entry.batchSize = e.value("batchSize", 0);
            entry.enginePath = e.value("enginePath", "");
            if (e.contains("inputShape") && e["inputShape"].is_array()) {
                for (const auto& v : e["inputShape"]) {
                    entry.inputShape.push_back(v.get<int>());
                }
            }
            if (e.contains("outputShape") && e["outputShape"].is_array()) {
                for (const auto& v : e["outputShape"]) {
                    entry.outputShape.push_back(v.get<int>());
                }
            }
            m.engines.push_back(entry);
        }
    }
    return m;
}

void validateEngineManifest(const EngineManifest& manifest, const ModelMetadata& metadata, int batchMin, int batchMax) {
    auto fail = [](const std::string& msg) { throw std::runtime_error("Manifest validation failed: " + msg); };

    if (manifest.inputName != metadata.inputName) {
        fail("inputName mismatch with metadata");
    }
    if (manifest.outputName != metadata.outputName) {
        fail("outputName mismatch with metadata");
    }
    if (manifest.inputWidth != metadata.inputWidth || manifest.inputHeight != metadata.inputHeight) {
        fail("input size mismatch with metadata");
    }
    if (manifest.modelSha256 != metadata.modelSha256) {
        fail("modelSha256 mismatch with metadata (possible stale engine)");
    }

    for (int b = batchMin; b <= batchMax; ++b) {
        bool found = false;
        for (const auto& e : manifest.engines) {
            if (e.batchSize == b) {
                found = true;
                if (!std::filesystem::exists(e.enginePath)) {
                    // Disk-6T 是慢速盘，可能出现瞬时 stat 延迟，重试几次。
                    bool recovered = false;
                    for (int retry = 0; retry < 5; ++retry) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        if (std::filesystem::exists(e.enginePath)) {
                            recovered = true;
                            break;
                        }
                    }
                    if (!recovered) {
                        fail("engine file missing for batch " + std::to_string(b) + ": " + e.enginePath);
                    }
                }
                const std::vector<int> expectedInput = {b, modelChannelCount, modelInputWidth, modelInputHeight};
                const std::vector<int> expectedOutput = {b, modelOutputChannels, modelAnchorCount};
                if (e.inputShape != expectedInput) {
                    fail("input shape mismatch for batch " + std::to_string(b));
                }
                if (e.outputShape != expectedOutput) {
                    fail("output shape mismatch for batch " + std::to_string(b));
                }
                break;
            }
        }
        if (!found) {
            fail("manifest missing engine entry for batch " + std::to_string(b));
        }
    }

    logInfo("Engine manifest validation passed");
}
