/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: modelTool CLI 入口。负责参数解析、依赖自检与运行模式判定；
              engine 构建由后续 Task 接入。
*/

#include "appConfig.h"
#include "engineBuilder.h"
#include "int8Calibrator.h"
#include "jsonUtils.h"
#include "logger.h"
#include "metadata.h"

#include <exception>
#include <iostream>
#include <string>

namespace {

void logArgv(int argc, char** argv) {
    for (int i = 0; i < argc; ++i) {
        logDebug("argv[" + std::to_string(i) + "]=" + std::string(argv[i]));
    }
}

void logModelToolConfig(const ModelToolConfig& config) {
    logDebug("onnx=" + config.onnx);
    logDebug("metadata=" + config.metadata);
    logDebug("calibDir=" + config.calibDir);
    logDebug("engineDir=" + config.engineDir);
    logDebug("batchMin=" + std::to_string(config.batchMin));
    logDebug("batchMax=" + std::to_string(config.batchMax));
    logDebug("selfCheck=" + std::string(config.selfCheck ? "true" : "false"));
    logDebug("debug=" + std::string(config.debug ? "true" : "false"));
}

} // namespace

int main(int argc, char** argv) {
    ModelToolConfig config;
    try {
        config = parseModelToolArgs(argc, argv);
    } catch (const std::exception& e) {
        initLogger(false);
        logError(std::string("Argument parsing failed: ") + e.what());
        printModelToolUsage();
        return 2;
    }

    initLogger(config.debug);

    if (config.help) {
        printModelToolUsage();
        return 0;
    }

    logArgv(argc, argv);
    logModelToolConfig(config);

    try {
        logDebug("resolved mode: " + modelToolModeName(config));
        validateModelToolConfig(config);

        if (config.selfCheck) {
            runDependencySelfCheck();
            if (!config.metadata.empty()) {
                ModelMetadata metadata = loadModelMetadata(config.metadata);
                validateModelMetadata(metadata);
            }
            if (!config.calibDir.empty()) {
                std::string cachePath = config.engineDir.empty()
                    ? std::string("engines/best.640x640.int8.calib.cache")
                    : (config.engineDir + "/best.640x640.int8.calib.cache");
                Int8Calibrator calibrator(config.calibDir, cachePath, config.batchMin,
                                          modelInputWidth, modelInputHeight, config.debug);
                calibrator.selfCheck();
            }
            logInfo("Self check passed");
            return 0;
        }

        // 正式构建路径
        ModelMetadata metadata = loadModelMetadata(config.metadata);
        validateModelMetadata(metadata);
        BuildOptions options;
        options.onnxPath = config.onnx;
        options.metadataPath = config.metadata;
        options.calibDir = config.calibDir;
        options.engineDir = config.engineDir;
        options.batchMin = config.batchMin;
        options.batchMax = config.batchMax;
        options.debug = config.debug;
        EngineManifest manifest = buildEngines(options, metadata);
        validateEngineManifest(manifest, metadata, config.batchMin, config.batchMax);
        logInfo("Engine build completed: " + std::to_string(static_cast<long long>(manifest.engines.size())) +
                " engine(s), manifest at " + config.engineDir + "/engineManifest.json");
        return 0;
    } catch (const std::exception& e) {
        logError(e.what());
        return 1;
    }
    return 0;
}
