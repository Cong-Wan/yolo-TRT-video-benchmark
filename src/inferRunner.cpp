/*
Author: wilbur
Version: 1.1
Date: 2026-06-27
Description: TensorRT runtime 推理实现。加载 engine、校验 shape、warm-up、dummy 推理。
    inferBatch 的 GPU 预处理接入由后续 Task 完成。
    1.1: 清理 load 误导注释、warmup 日志小数化。
*/

#include "inferRunner.h"

#include "cudaUtils.h"
#include "gpuPreprocess.h"
#include "logger.h"

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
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
            default:
                if (debug_) {
                    logDebug(text);
                }
                break;
        }
    }

private:
    bool debug_ = false;
};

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

std::string fmtMs(double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << v;
    return os.str();
}

} // namespace

InferRunner::InferRunner(std::string enginePath, const ModelMetadata& metadata, int batchSize, bool debug)
    : enginePath_(std::move(enginePath)),
      metadata_(metadata),
      batchSize_(batchSize),
      debug_(debug) {}

InferRunner::~InferRunner() {
    delete context_;
    delete engine_;
    if (ownsStream_ && stream_) {
        cudaStreamDestroy(stream_);
    }
}

int InferRunner::batchSize() const {
    return batchSize_;
}

void InferRunner::load() {
    // CUDA device/context 由 pipeline 统一初始化，这里不再调用 cudaSetDevice，避免切换出共享 context。

    // 读取 engine 文件
    std::ifstream in(enginePath_, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Failed to open engine: " + enginePath_);
    }
    std::streamsize size = in.tellg();
    if (size <= 0) {
        throw std::runtime_error("Empty engine file: " + enginePath_);
    }
    in.seekg(0, std::ios::beg);
    std::vector<char> data(static_cast<size_t>(size));
    if (!in.read(data.data(), size)) {
        throw std::runtime_error("Failed to read engine: " + enginePath_);
    }
    logDebug("engine path=" + enginePath_ + " sizeBytes=" + std::to_string(data.size()));

    TrtLogger logger(debug_);
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    if (!runtime) {
        throw std::runtime_error("createInferRuntime failed");
    }
    logDebug("TensorRT runtime version: " + std::to_string(NV_TENSORRT_MAJOR) + "." +
             std::to_string(NV_TENSORRT_MINOR) + "." + std::to_string(NV_TENSORRT_PATCH));

    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(data.data(), data.size()));
    if (!engine) {
        throw std::runtime_error("deserializeCudaEngine failed: " + enginePath_);
    }

    // 查找 input/output tensor 并校验
    bool foundInput = false;
    bool foundOutput = false;
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
        const char* name = engine->getIOTensorName(i);
        if (std::string(name) == metadata_.inputName) {
            foundInput = true;
            if (engine->getTensorDataType(metadata_.inputName.c_str()) != nvinfer1::DataType::kFLOAT) {
                throw std::runtime_error("engine input dtype is not FLOAT");
            }
            logDebug("input tensor=" + std::string(name) + " dtype=float shape=" +
                     dimsToString(engine->getTensorShape(metadata_.inputName.c_str())));
        } else if (std::string(name) == metadata_.outputName) {
            foundOutput = true;
            logDebug("output tensor=" + std::string(name) + " dtype=" +
                     std::string(engine->getTensorDataType(metadata_.outputName.c_str()) == nvinfer1::DataType::kFLOAT
                                     ? "float"
                                     : "other") +
                     " shape=" + dimsToString(engine->getTensorShape(metadata_.outputName.c_str())));
        }
    }
    if (!foundInput) {
        throw std::runtime_error("engine has no input tensor '" + metadata_.inputName + "'");
    }
    if (!foundOutput) {
        throw std::runtime_error("engine has no output tensor '" + metadata_.outputName + "'");
    }

    std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
    nvinfer1::Dims4 inputDims;
    inputDims.nbDims = 4;
    inputDims.d[0] = batchSize_;
    inputDims.d[1] = modelChannelCount;
    inputDims.d[2] = metadata_.inputHeight;
    inputDims.d[3] = metadata_.inputWidth;
    if (!context->setInputShape(metadata_.inputName.c_str(), inputDims)) {
        throw std::runtime_error("setInputShape failed for batch " + std::to_string(batchSize_));
    }
    nvinfer1::Dims outDims = context->getTensorShape(metadata_.outputName.c_str());
    std::vector<int> outShape;
    for (int i = 0; i < outDims.nbDims; ++i) {
        outShape.push_back(outDims.d[i]);
    }
    std::vector<int> expected = {batchSize_, modelOutputChannels, modelAnchorCount};
    if (outShape != expected) {
        throw std::runtime_error("output shape mismatch: got [" + dimsToString(outDims) +
                                 "] expected [batch,7,8400] for batch " + std::to_string(batchSize_));
    }
    logDebug("input shape=" + dimsToString(inputDims) + " output shape=" + dimsToString(outDims));

    // 分配 buffer
    size_t inputBytes = static_cast<size_t>(batchSize_) * modelChannelCount * metadata_.inputWidth *
                        metadata_.inputHeight * sizeof(float);
    size_t outputBytes = static_cast<size_t>(batchSize_) * modelOutputChannels * modelAnchorCount * sizeof(float);
    inputBuffer_.allocate(inputBytes);
    outputBuffer_.allocate(outputBytes);
    hostOutputBuffer_.allocate(outputBytes);
    logDebug("buffer bytes: input=" + std::to_string(inputBytes) + " output=" + std::to_string(outputBytes));

    if (!context->setTensorAddress(metadata_.inputName.c_str(), inputBuffer_.data())) {
        throw std::runtime_error("setTensorAddress(input) failed");
    }
    if (!context->setTensorAddress(metadata_.outputName.c_str(), outputBuffer_.data())) {
        throw std::runtime_error("setTensorAddress(output) failed");
    }

    if (!stream_) {
        checkCuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
        ownsStream_ = true;
    }

    // engine/context 必须存活到 warmup/infer，转移所有权到裸指针成员，析构时 delete。
    // runtime 生命周期保持原实现不变；本任务只清理 engine/context 的误导注释，不扩展改动范围。
    runtime.release();
    engine_ = engine.release();
    context_ = context.release();
    logDebug("InferRunner loaded: engine/context retained, ownsStream=" +
             std::string(ownsStream_ ? "true" : "false"));
}

void InferRunner::warmup(int warmupBatches) {
    if (!context_) {
        throw std::runtime_error("InferRunner::warmup called before load");
    }
    checkCuda(cudaMemsetAsync(inputBuffer_.data(), 0, inputBuffer_.sizeBytes(), stream_),
              "warmup cudaMemsetAsync");
    CudaEventTimer timer;
    timer.recordStart(stream_);
    for (int i = 0; i < warmupBatches; ++i) {
        if (!context_->enqueueV3(stream_)) {
            throw std::runtime_error("warmup enqueueV3 failed at iteration " + std::to_string(i));
        }
    }
    timer.recordStop(stream_);
    checkCuda(cudaStreamSynchronize(stream_), "warmup cudaStreamSynchronize");
    float elapsed = timer.elapsedMs();
    logInfo("warmup done: " + std::to_string(warmupBatches) + " batches in " + fmtMs(elapsed) + " ms");
}

BatchResult InferRunner::inferDummyOnce() {
    if (!context_) {
        throw std::runtime_error("InferRunner::inferDummyOnce called before load");
    }
    checkCuda(cudaMemsetAsync(inputBuffer_.data(), 0, inputBuffer_.sizeBytes(), stream_),
              "dummy infer cudaMemsetAsync");
    if (!context_->enqueueV3(stream_)) {
        throw std::runtime_error("dummy enqueueV3 failed");
    }
    checkCuda(cudaMemcpyAsync(hostOutputBuffer_.data(), outputBuffer_.data(),
                              outputBuffer_.sizeBytes(), cudaMemcpyDeviceToHost, stream_),
              "dummy D2H copy");
    checkCuda(cudaStreamSynchronize(stream_), "dummy cudaStreamSynchronize");

    size_t count = outputBuffer_.sizeBytes() / sizeof(float);
    const float* out = static_cast<const float*>(hostOutputBuffer_.data());
    float mn = 0.0f;
    float mx = 0.0f;
    bool hasNan = false;
    bool hasInf = false;
    for (size_t i = 0; i < count; ++i) {
        float v = out[i];
        if (std::isnan(v)) {
            hasNan = true;
        }
        if (std::isinf(v)) {
            hasInf = true;
        }
        if (i == 0) {
            mn = mx = v;
        } else {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    if (hasNan) {
        throw std::runtime_error("dummy inference output contains NaN");
    }
    if (hasInf) {
        throw std::runtime_error("dummy inference output contains Inf");
    }
    logDebug("dummy output min=" + std::to_string(mn) + " max=" + std::to_string(mx));

    BatchResult result;
    result.batchId = 0;
    result.realFrameCount = batchSize_;
    result.frameIds.assign(static_cast<size_t>(batchSize_), 0);
    result.hostOutput.assign(out, out + count);
    logInfo("dummy inference passed");
    return result;
}

BatchResult InferRunner::inferBatch(const std::vector<GpuFrame>& frames, cudaStream_t /*stream*/) {
    if (!context_) {
        throw std::runtime_error("InferRunner::inferBatch called before load");
    }
    if (static_cast<int>(frames.size()) != batchSize_) {
        throw std::runtime_error("inferBatch frame count mismatch: got " +
                                 std::to_string(frames.size()) + " expected " + std::to_string(batchSize_));
    }

    CudaEventTimer preTimer;
    CudaEventTimer inferTimer;
    CudaEventTimer copyTimer;

    // GPU 预处理：每帧 NV12 -> NCHW RGB float32
    std::vector<LetterboxParams> params;
    params.reserve(frames.size());
    preTimer.recordStart(stream_);
    for (int i = 0; i < batchSize_; ++i) {
        const GpuFrame& f = frames[i];
        LetterboxParams lb = computeLetterboxParams(f.width, f.height, metadata_.inputWidth, metadata_.inputHeight);
        params.push_back(lb);
        preprocessNv12ToNchw(f.data0, f.data1, f.width, f.height,
                             f.linesize0, f.linesize1,
                             static_cast<float*>(inputBuffer_.data()),
                             i, batchSize_, metadata_.inputWidth, metadata_.inputHeight, lb, stream_);
    }
    preTimer.recordStop(stream_);

    // 推理
    inferTimer.recordStart(stream_);
    if (!context_->enqueueV3(stream_)) {
        throw std::runtime_error("inferBatch enqueueV3 failed");
    }
    inferTimer.recordStop(stream_);

    // D2H
    copyTimer.recordStart(stream_);
    checkCuda(cudaMemcpyAsync(hostOutputBuffer_.data(), outputBuffer_.data(),
                              outputBuffer_.sizeBytes(), cudaMemcpyDeviceToHost, stream_),
              "inferBatch D2H copy");
    copyTimer.recordStop(stream_);
    checkCuda(cudaStreamSynchronize(stream_), "inferBatch synchronize");

    BatchResult result;
    result.realFrameCount = batchSize_;
    result.letterboxParams = params;
    result.preprocessMs = preTimer.elapsedMs();
    result.inferenceMs = inferTimer.elapsedMs();
    result.outputCopyMs = copyTimer.elapsedMs();
    result.hostOutput.assign(static_cast<const float*>(hostOutputBuffer_.data()),
                             static_cast<const float*>(hostOutputBuffer_.data()) +
                                 outputBuffer_.sizeBytes() / sizeof(float));
    return result;
}
