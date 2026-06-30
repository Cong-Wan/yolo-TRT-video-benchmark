/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: TensorRT INT8 engine 构建接口。从 ONNX 为每个 batch 构建固定 shape 的
    INT8 engine，使用 INT8 calibrator 标定，反序列化校验后写出 engineManifest.json。
*/

#pragma once

#include "metadata.h"

#include <string>

struct BuildOptions {
    std::string onnxPath;
    std::string metadataPath;
    std::string calibDir;
    std::string engineDir;
    int batchMin = 1;
    int batchMax = 8;
    bool debug = false;
};

EngineManifest buildEngines(const BuildOptions& options, const ModelMetadata& metadata);
