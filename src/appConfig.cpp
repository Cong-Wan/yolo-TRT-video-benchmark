/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: 命令行参数解析、校验与依赖自检的实现。
*/

#include "appConfig.h"

#include "logger.h"
#include "metadata.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

std::string takeValue(int argc, char** argv, int& index, const std::string& name) {
    if (index + 1 >= argc) {
        throw std::runtime_error("Missing value for option --" + name);
    }
    return std::string(argv[++index]);
}

int parseInt(const std::string& name, const std::string& value) {
    try {
        size_t consumed = 0;
        int result = std::stoi(value, &consumed);
        if (consumed != value.size()) {
            throw std::runtime_error("Invalid integer for --" + name + ": " + value);
        }
        return result;
    } catch (const std::runtime_error&) {
        throw;
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid integer for --" + name + ": " + value);
    }
}

float parseFloat(const std::string& name, const std::string& value) {
    try {
        size_t consumed = 0;
        float result = std::stof(value, &consumed);
        if (consumed != value.size()) {
            throw std::runtime_error("Invalid float for --" + name + ": " + value);
        }
        return result;
    } catch (const std::runtime_error&) {
        throw;
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid float for --" + name + ": " + value);
    }
}

} // namespace

ModelToolConfig parseModelToolArgs(int argc, char** argv) {
    ModelToolConfig config;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--onnx") {
            config.onnx = takeValue(argc, argv, i, "onnx");
        } else if (arg == "--metadata") {
            config.metadata = takeValue(argc, argv, i, "metadata");
        } else if (arg == "--calibDir") {
            config.calibDir = takeValue(argc, argv, i, "calibDir");
        } else if (arg == "--engineDir") {
            config.engineDir = takeValue(argc, argv, i, "engineDir");
        } else if (arg == "--batchMin") {
            config.batchMin = parseInt("batchMin", takeValue(argc, argv, i, "batchMin"));
        } else if (arg == "--batchMax") {
            config.batchMax = parseInt("batchMax", takeValue(argc, argv, i, "batchMax"));
        } else if (arg == "--selfCheck") {
            config.selfCheck = true;
        } else if (arg == "--debug") {
            config.debug = true;
        } else if (arg == "--help" || arg == "-h") {
            config.help = true;
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }
    return config;
}

PerfTestConfig parsePerfTestArgs(int argc, char** argv) {
    PerfTestConfig config;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--video") {
            config.video = takeValue(argc, argv, i, "video");
        } else if (arg == "--engineDir") {
            config.engineDir = takeValue(argc, argv, i, "engineDir");
        } else if (arg == "--metadata") {
            config.metadata = takeValue(argc, argv, i, "metadata");
        } else if (arg == "--batchMin") {
            config.batchMin = parseInt("batchMin", takeValue(argc, argv, i, "batchMin"));
        } else if (arg == "--batchMax") {
            config.batchMax = parseInt("batchMax", takeValue(argc, argv, i, "batchMax"));
        } else if (arg == "--runs") {
            config.runs = parseInt("runs", takeValue(argc, argv, i, "runs"));
        } else if (arg == "--maxFrames") {
            config.maxFrames = parseInt("maxFrames", takeValue(argc, argv, i, "maxFrames"));
        } else if (arg == "--warmupBatches") {
            config.warmupBatches = parseInt("warmupBatches", takeValue(argc, argv, i, "warmupBatches"));
        } else if (arg == "--confThreshold") {
            config.confThreshold = parseFloat("confThreshold", takeValue(argc, argv, i, "confThreshold"));
        } else if (arg == "--nmsIouThreshold") {
            config.nmsIouThreshold = parseFloat("nmsIouThreshold", takeValue(argc, argv, i, "nmsIouThreshold"));
        } else if (arg == "--maxDetections") {
            config.maxDetections = parseInt("maxDetections", takeValue(argc, argv, i, "maxDetections"));
        } else if (arg == "--reportDir") {
            config.reportDir = takeValue(argc, argv, i, "reportDir");
        } else if (arg == "--decodeOnly") {
            config.decodeOnly = true;
        } else if (arg == "--inferOnly") {
            config.inferOnly = true;
        } else if (arg == "--postOnly") {
            config.postOnly = true;
        } else if (arg == "--selfCheck") {
            config.selfCheck = true;
        } else if (arg == "--debug") {
            config.debug = true;
        } else if (arg == "--help" || arg == "-h") {
            config.help = true;
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }
    return config;
}

void validateModelToolConfig(const ModelToolConfig& config) {
    if (config.batchMin < 1) {
        throw std::runtime_error("--batchMin must be >= 1");
    }
    if (config.batchMax > 8) {
        throw std::runtime_error("--batchMax must be <= 8");
    }
    if (config.batchMin > config.batchMax) {
        throw std::runtime_error("--batchMin must be <= --batchMax");
    }
    if (config.selfCheck) {
        // selfCheck 模式只要求依赖路径，onnx/metadata/calibDir/engineDir 均可选
        return;
    }
    // 正常构建模式
    if (config.onnx.empty()) {
        throw std::runtime_error("--onnx is required for engine build");
    }
    if (config.metadata.empty()) {
        throw std::runtime_error("--metadata is required for engine build");
    }
    if (config.calibDir.empty()) {
        throw std::runtime_error("--calibDir is required for engine build");
    }
    if (config.engineDir.empty()) {
        throw std::runtime_error("--engineDir is required for engine build");
    }
}

void validatePerfTestConfig(const PerfTestConfig& config) {
    if (config.batchMin < 1) {
        throw std::runtime_error("--batchMin must be >= 1");
    }
    if (config.batchMax > 8) {
        throw std::runtime_error("--batchMax must be <= 8");
    }
    if (config.batchMin > config.batchMax) {
        throw std::runtime_error("--batchMin must be <= --batchMax");
    }
    if (config.runs < 1) {
        throw std::runtime_error("--runs must be >= 1");
    }
    if (config.maxFrames < 0) {
        throw std::runtime_error("--maxFrames must be >= 0");
    }
    if (config.warmupBatches < 0) {
        throw std::runtime_error("--warmupBatches must be >= 0");
    }
    if (config.confThreshold <= 0.0f || config.confThreshold >= 1.0f) {
        throw std::runtime_error("--confThreshold must be in (0, 1)");
    }
    if (config.nmsIouThreshold <= 0.0f || config.nmsIouThreshold >= 1.0f) {
        throw std::runtime_error("--nmsIouThreshold must be in (0, 1)");
    }
    if (config.maxDetections < 1) {
        throw std::runtime_error("--maxDetections must be >= 1");
    }

    int modeCount = (config.decodeOnly ? 1 : 0) + (config.inferOnly ? 1 : 0) + (config.postOnly ? 1 : 0);
    if (modeCount > 1) {
        throw std::runtime_error("--decodeOnly, --inferOnly and --postOnly are mutually exclusive");
    }

    if (config.selfCheck) {
        // selfCheck 优先执行，仅要求依赖路径；metadata 可选
        return;
    }
    if (config.decodeOnly) {
        if (config.video.empty()) {
            throw std::runtime_error("--video is required for --decodeOnly");
        }
        return;
    }
    if (config.inferOnly) {
        if (config.metadata.empty()) {
            throw std::runtime_error("--metadata is required for --inferOnly");
        }
        if (config.engineDir.empty()) {
            throw std::runtime_error("--engineDir is required for --inferOnly");
        }
        return;
    }
    if (config.postOnly) {
        if (config.metadata.empty()) {
            throw std::runtime_error("--metadata is required for --postOnly");
        }
        return;
    }
    // 正式 run
    if (config.video.empty()) {
        throw std::runtime_error("--video is required");
    }
    if (config.engineDir.empty()) {
        throw std::runtime_error("--engineDir is required");
    }
    if (config.metadata.empty()) {
        throw std::runtime_error("--metadata is required");
    }
}

std::string modelToolModeName(const ModelToolConfig& config) {
    if (config.selfCheck) {
        if (!config.calibDir.empty()) {
            return "selfCheckCalib";
        }
        if (!config.metadata.empty()) {
            return "selfCheckMetadata";
        }
        return "selfCheckOnly";
    }
    return "build";
}

std::string perfTestModeName(const PerfTestConfig& config) {
    if (config.selfCheck) {
        return "selfCheck";
    }
    if (config.decodeOnly) {
        return "decodeOnly";
    }
    if (config.inferOnly) {
        return "inferOnly";
    }
    if (config.postOnly) {
        return "postOnly";
    }
    return "fullRun";
}

void runDependencySelfCheck() {
    namespace fs = std::filesystem;
    logDebug(std::string("TensorRT_ROOT=") + paths::tensorRtRoot);

    auto check = [](const char* label, const char* path) {
        if (!fs::exists(path)) {
            throw std::runtime_error(std::string("Dependency missing: ") + label + " (" + path + ")");
        }
        logDebug(std::string(label) + " (" + path + ") exists");
    };

    check("TensorRT_ROOT", paths::tensorRtRoot);
    check("TensorRT include", paths::tensorRtInclude);
    check("TensorRT lib", paths::tensorRtLib);
    check("FFmpeg root", paths::ffmpegRoot);
    check("FFmpeg pkg-config", paths::ffmpegPkgConfig);
    check("OpenCV_DIR", paths::openCvDir);
    check("CUDA root", paths::cudaRoot);
    check("NVML header", paths::nvmlHeader);
    check("NVML lib", paths::nvmlLib);
}

void printModelToolUsage() {
    std::cout <<
        "Usage: modelTool [options]\n"
        "Options:\n"
        "  --onnx <path>        ONNX model path\n"
        "  --metadata <path>    metadata json path\n"
        "  --calibDir <path>    INT8 calibration image directory\n"
        "  --engineDir <path>   engine output directory\n"
        "  --batchMin <int>     minimum batch size (default 1)\n"
        "  --batchMax <int>     maximum batch size (default 8)\n"
        "  --selfCheck          run dependency self check\n"
        "  --debug              verbose logging\n"
        "  --help               show this help\n";
}

void printPerfTestUsage() {
    std::cout <<
        "Usage: perfTest [options]\n"
        "Options:\n"
        "  --video <path>          input video path\n"
        "  --engineDir <path>      engine directory\n"
        "  --metadata <path>       metadata json path\n"
        "  --batchMin <int>        minimum batch size (default 1)\n"
        "  --batchMax <int>        maximum batch size (default 8)\n"
        "  --runs <int>            runs per batch (default 3)\n"
        "  --maxFrames <int>       max frames, 0 for full video (default 0)\n"
        "  --warmupBatches <int>   warmup batches (default 10)\n"
        "  --confThreshold <f>     confidence threshold (default 0.25)\n"
        "  --nmsIouThreshold <f>   NMS IoU threshold (default 0.45)\n"
        "  --maxDetections <int>   max detections per frame (default 300)\n"
        "  --reportDir <path>      report output directory (default reports)\n"
        "  --decodeOnly            only decode video\n"
        "  --inferOnly             only run inference\n"
        "  --postOnly              only run postprocessing self check\n"
        "  --selfCheck             run dependency self check\n"
        "  --debug                 verbose logging\n"
        "  --help                  show this help\n";
}
