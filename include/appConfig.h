/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: 命令行参数解析与合法性校验。定义 ModelToolConfig 与 PerfTestConfig，
              并提供 modelTool / perfTest 的参数解析、参数校验与依赖自检函数。
*/

#pragma once

#include <string>

struct ModelToolConfig {
    std::string onnx;
    std::string metadata;
    std::string calibDir;
    std::string engineDir;
    int batchMin = 1;
    int batchMax = 8;
    bool selfCheck = false;
    bool debug = false;
    bool help = false;
};

struct PerfTestConfig {
    std::string video;
    std::string engineDir;
    std::string metadata;
    int batchMin = 1;
    int batchMax = 8;
    int runs = 3;
    int maxFrames = 0;
    int warmupBatches = 10;
    float confThreshold = 0.25f;
    float nmsIouThreshold = 0.45f;
    int maxDetections = 300;
    std::string reportDir = "reports";
    bool decodeOnly = false;
    bool inferOnly = false;
    bool postOnly = false;
    bool selfCheck = false;
    bool debug = false;
    bool help = false;
};

ModelToolConfig parseModelToolArgs(int argc, char** argv);
PerfTestConfig parsePerfTestArgs(int argc, char** argv);

void validateModelToolConfig(const ModelToolConfig& config);
void validatePerfTestConfig(const PerfTestConfig& config);

// 判定 modelTool 的运行模式，用于 debug 输出。
std::string modelToolModeName(const ModelToolConfig& config);
// 判定 perfTest 的运行模式，用于 debug 输出。
std::string perfTestModeName(const PerfTestConfig& config);

// 依赖路径自检：逐条检查并 logDebug，缺失则抛 std::runtime_error。
void runDependencySelfCheck();

void printModelToolUsage();
void printPerfTestUsage();
