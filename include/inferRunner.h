/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: TensorRT runtime 推理接口。加载 engine、设置 input shape、校验 output shape、
    分配 device/pinned buffer、执行 warm-up 与 dummy 推理，并校验输出无 NaN/Inf。
*/

#pragma once

#include "cudaUtils.h"
#include "frameTypes.h"
#include "metadata.h"

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace nvinfer1 {
class ICudaEngine;
class IExecutionContext;
}

class InferRunner {
public:
    InferRunner(std::string enginePath, const ModelMetadata& metadata, int batchSize, bool debug);
    ~InferRunner();

    InferRunner(const InferRunner&) = delete;
    InferRunner& operator=(const InferRunner&) = delete;

    void load();
    void warmup(int warmupBatches);
    BatchResult inferDummyOnce();
    BatchResult inferBatch(const std::vector<GpuFrame>& frames, cudaStream_t stream);

    int batchSize() const;

private:
    std::string enginePath_;
    const ModelMetadata& metadata_;
    int batchSize_;
    bool debug_;

    DeviceBuffer inputBuffer_;
    DeviceBuffer outputBuffer_;
    PinnedHostBuffer hostOutputBuffer_;
    cudaStream_t stream_ = nullptr;
    bool ownsStream_ = false;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;
};
