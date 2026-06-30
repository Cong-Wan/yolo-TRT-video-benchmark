/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: TensorRT INT8 engine 构建实现。解析 ONNX，为每个 batch 建立固定 optimization
    profile，启用 INT8(+FP16 fallback)，使用 Int8Calibrator 标定，序列化、反序列化校验后
    写出 engineManifest.json。
*/

#include "engineBuilder.h"

#include "cudaUtils.h"
#include "int8Calibrator.h"
#include "jsonUtils.h"
#include "logger.h"
#include "metadata.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class TrtLogger : public nvinfer1::ILogger {
public:
    explicit TrtLogger(bool debug) : debug_(debug) {}
    void log(Severity severity, const char* msg) noexcept override {
        std::string text = std::string("[TensorRT] ") + (msg ? msg : "");
        switch (severity) {
            case Severity::kINTERNAL_ERROR:
            case Severity::kERROR:
                logError(text);
                break;
            case Severity::kWARNING:
                logWarn(text);
                break;
            case Severity::kINFO:
                if (debug_) {
                    logInfo(text);
                }
                break;
            default: // VERBOSE
                if (debug_) {
                    logDebug(text);
                }
                break;
        }
    }

private:
    bool debug_ = false;
};

std::string trtVersionString() {
    return std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
           std::to_string(NV_TENSORRT_PATCH);
}

std::string cudaRuntimeVersionString() {
    int version = 0;
    cudaRuntimeGetVersion(&version);
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

std::string currentUtcIso8601() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return std::string(buf);
}

std::string dimsToString(const nvinfer1::Dims& dims) {
    std::string s = "[";
    for (int i = 0; i < dims.nbDims; ++i) {
        s += std::to_string(dims.d[i]);
        if (i + 1 < dims.nbDims) {
            s += ",";
        }
    }
    s += "]";
    return s;
}

std::string shapeVecToString(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        s += std::to_string(v[i]);
        if (i + 1 < v.size()) {
            s += ",";
        }
    }
    s += "]";
    return s;
}

} // namespace

EngineManifest buildEngines(const BuildOptions& options, const ModelMetadata& metadata) {
    namespace fs = std::filesystem;
    checkCuda(cudaSetDevice(0), "cudaSetDevice(0) at start of buildEngines");

    fs::create_directories(options.engineDir);
    std::string cachePath = options.engineDir + "/best.640x640.int8.calib.cache";

    TrtLogger logger(options.debug);
    std::string trtVersion = trtVersionString();
    std::string cudaVersion = cudaRuntimeVersionString();
    logInfo("TensorRT version: " + trtVersion);
    logDebug("ONNX path: " + options.onnxPath);
    logDebug("CUDA runtime version: " + cudaVersion);

    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) {
        throw std::runtime_error("createInferBuilder failed");
    }

    uint32_t flag = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(flag));
    if (!network) {
        throw std::runtime_error("createNetworkV2 failed");
    }
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser) {
        throw std::runtime_error("createParser failed");
    }

    logDebug("parsing ONNX: " + options.onnxPath);
    if (!parser->parseFromFile(options.onnxPath.c_str(),
                               static_cast<int32_t>(nvinfer1::ILogger::Severity::kWARNING))) {
        for (int32_t i = 0; i < parser->getNbErrors(); ++i) {
            auto* err = parser->getError(i);
            logError(std::string("ONNX parser error[") + std::to_string(i) + "]: " +
                     (err ? err->desc() : "<null>"));
        }
        throw std::runtime_error("Failed to parse ONNX: " + options.onnxPath);
    }

    if (network->getNbInputs() < 1) {
        throw std::runtime_error("ONNX network has no input tensor");
    }
    if (network->getNbOutputs() < 1) {
        throw std::runtime_error("ONNX network has no output tensor");
    }
    std::string inputName = network->getInput(0)->getName();
    std::string outputName = network->getOutput(0)->getName();
    if (inputName != metadata.inputName) {
        throw std::runtime_error("ONNX input name mismatch: got '" + inputName + "', expected '" + metadata.inputName + "'");
    }
    if (outputName != metadata.outputName) {
        throw std::runtime_error("ONNX output name mismatch: got '" + outputName + "', expected '" + metadata.outputName + "'");
    }
    nvinfer1::Dims inDims = network->getInput(0)->getDimensions();
    if (inDims.nbDims != 4 || inDims.d[1] != modelChannelCount) {
        throw std::runtime_error("ONNX input shape unexpected: " + dimsToString(inDims));
    }
    logDebug("parser input=" + inputName + " dims=" + dimsToString(inDims));
    nvinfer1::Dims outDims = network->getOutput(0)->getDimensions();
    logDebug("parser output=" + outputName + " dims=" + dimsToString(outDims));

    bool fp16 = builder->platformHasFastFp16();
    logDebug("platform fast FP16=" + std::string(fp16 ? "true" : "false"));

    EngineManifest manifest;
    manifest.modelPath = metadata.modelPath;
    manifest.modelSha256 = metadata.modelSha256;
    manifest.onnxPath = options.onnxPath;
    manifest.metadataPath = options.metadataPath;
    manifest.inputName = metadata.inputName;
    manifest.outputName = metadata.outputName;
    manifest.inputWidth = metadata.inputWidth;
    manifest.inputHeight = metadata.inputHeight;
    manifest.inputLayout = metadata.inputLayout;
    manifest.tensorRtVersion = trtVersion;
    manifest.cudaVersion = cudaVersion;
    manifest.calibrationCachePath = cachePath;
    manifest.buildTimeUtc = currentUtcIso8601();

    for (int batch = options.batchMin; batch <= options.batchMax; ++batch) {
        logInfo("Building INT8 engine for batch " + std::to_string(batch));

        nvinfer1::Dims4 profileDims;
        profileDims.nbDims = 4;
        profileDims.d[0] = batch;
        profileDims.d[1] = modelChannelCount;
        profileDims.d[2] = metadata.inputHeight;
        profileDims.d[3] = metadata.inputWidth;
        logDebug("batch " + std::to_string(batch) + " profile shape=" + dimsToString(profileDims));

        std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
        if (!config) {
            throw std::runtime_error("createBuilderConfig failed");
        }
        config->setFlag(nvinfer1::BuilderFlag::kINT8);
        if (fp16) {
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
        }
        config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 4ULL * 1024ULL * 1024ULL * 1024ULL);

        nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
        profile->setDimensions(metadata.inputName.c_str(), nvinfer1::OptProfileSelector::kMIN, profileDims);
        profile->setDimensions(metadata.inputName.c_str(), nvinfer1::OptProfileSelector::kOPT, profileDims);
        profile->setDimensions(metadata.inputName.c_str(), nvinfer1::OptProfileSelector::kMAX, profileDims);
        config->addOptimizationProfile(profile);

        Int8Calibrator calibrator(options.calibDir, cachePath, batch, metadata.inputWidth,
                                  metadata.inputHeight, options.debug);
        config->setInt8Calibrator(&calibrator);
        config->setCalibrationProfile(profile);

        auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<nvinfer1::IHostMemory> serialized(builder->buildSerializedNetwork(*network, *config));
        if (!serialized) {
            throw std::runtime_error("buildSerializedNetwork failed for batch " + std::to_string(batch));
        }
        auto t1 = std::chrono::steady_clock::now();
        double buildMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::string enginePath = options.engineDir + "/batch" + std::to_string(batch) + ".int8.engine";
        {
            std::ofstream out(enginePath, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("Failed to write engine: " + enginePath);
            }
            out.write(static_cast<const char*>(serialized->data()),
                      static_cast<std::streamsize>(serialized->size()));
        }
        logDebug("engine written: " + enginePath + " sizeBytes=" + std::to_string(serialized->size()));
        logDebug("calibration cache path: " + cachePath);

        // 反序列化并校验 output shape
        std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
        std::unique_ptr<nvinfer1::ICudaEngine> engine(
            runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
        if (!engine) {
            throw std::runtime_error("deserializeCudaEngine failed for batch " + std::to_string(batch));
        }
        if (engine->getTensorDataType(metadata.inputName.c_str()) != nvinfer1::DataType::kFLOAT) {
            throw std::runtime_error("engine input dtype is not FLOAT");
        }
        std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
        if (!context || !context->setInputShape(metadata.inputName.c_str(), profileDims)) {
            throw std::runtime_error("setInputShape failed for batch " + std::to_string(batch));
        }
        nvinfer1::Dims runtimeOutDims = context->getTensorShape(metadata.outputName.c_str());
        std::vector<int> outShape;
        for (int i = 0; i < runtimeOutDims.nbDims; ++i) {
            outShape.push_back(runtimeOutDims.d[i]);
        }
        std::vector<int> expectedOutput = {batch, modelOutputChannels, modelAnchorCount};
        if (outShape != expectedOutput) {
            throw std::runtime_error("engine output shape mismatch for batch " + std::to_string(batch) +
                                     ": got " + shapeVecToString(outShape) + ", expected " +
                                     shapeVecToString(expectedOutput));
        }
        logInfo("batch " + std::to_string(batch) + " output shape=" + shapeVecToString(outShape));

        EngineManifestEntry entry;
        entry.batchSize = batch;
        entry.enginePath = enginePath;
        entry.inputShape = {batch, modelChannelCount, metadata.inputWidth, metadata.inputHeight};
        entry.outputShape = expectedOutput;
        manifest.engines.push_back(entry);

        logInfo("batch " + std::to_string(batch) + " engine built in " +
                std::to_string(static_cast<long long>(buildMs)) + " ms");
    }

    std::string manifestPath = options.engineDir + "/engineManifest.json";
    writeEngineManifest(manifestPath, manifest);
    logInfo("Engine manifest written: " + manifestPath);
    return manifest;
}
