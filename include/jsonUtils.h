/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: JSON 读写与校验接口。基于 nlohmann/json，负责 metadata 读取校验、
              engine manifest 写出与加载校验。
*/

#pragma once

#include "metadata.h"

#include <string>

ModelMetadata loadModelMetadata(const std::string& path);
void validateModelMetadata(const ModelMetadata& metadata);

void writeEngineManifest(const std::string& path, const EngineManifest& manifest);
EngineManifest loadEngineManifest(const std::string& path);
void validateEngineManifest(const EngineManifest& manifest, const ModelMetadata& metadata, int batchMin, int batchMax);
