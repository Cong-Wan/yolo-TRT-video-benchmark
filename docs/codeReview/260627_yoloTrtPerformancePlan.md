# 代码审核报告 — docs/flare/20260627_yoloTrtPerformance.md

### 总览
- 审核文件：1 个计划文档
- 对照文件：`docs/recipe/20260626_yoloTrtPerformance_recipe.md`
- 发现问题：🔴 0 个 / 🟠 5 个 / 🟡 8 个 / 🔵 3 个
- 整体评价：主链路分解是合理的，任务顺序也基本符合“先导出/构建 engine，再解码/预处理/推理/后处理/报告”的依赖关系。但这份计划还不是完全可执行的交接文档，存在几个会导致编译失败、最终报告数据不完整，或 CUDA/NVDEC 零拷贝链路运行失败的关键缺口。

---

### 问题清单

### 🟠 High — 后续新增源文件没有明确加入 CMake target，容易在 Task 4+ 构建/链接失败

**位置**: `docs/flare/20260627_yoloTrtPerformance.md` Task 1 / 后续各 Task 的“运行验证”

**问题**: Task 1 只要求创建 `CMakeLists.txt` 并定义两个目标，但后续 Task 4-14 持续新增 `int8Calibrator.cpp`、`engineBuilder.cpp`、`gpuPreprocess.cu`、`videoDecoder.cpp`、`inferRunner.cpp`、`perfPipeline.cpp` 等源文件。计划没有要求每个 Task 同步修改 `CMakeLists.txt`，也没有要求 Task 1 预先把未来所有源文件以 stub 方式纳入 target。

后果是：
- main 文件开始调用新模块时，链接可能找不到符号；
- 或者新模块根本没编进可执行文件，但构建验证误通过；
- `.cu` 文件没加入 CUDA target 时，Task 6 之后必然不可靠。

**修复方案**: 在 Task 1 明确 CMake source 管理策略，推荐不要用宽泛 glob，而是在对应 Task 的“涉及文件”里加入 `CMakeLists.txt` 并要求追加源文件。例如：

```cmake
set(commonSources
    src/logger.cpp
    src/appConfig.cpp
    src/jsonUtils.cpp
    src/cudaUtils.cpp
    src/metrics.cpp
    src/reportWriter.cpp
)

set(modelToolSources
    src/modelToolMain.cpp
    src/int8Calibrator.cpp
    src/engineBuilder.cpp
)

set(perfTestSources
    src/perfTestMain.cpp
    src/gpuPreprocess.cu
    src/videoDecoder.cpp
    src/inferRunner.cpp
    src/postProcessor.cpp
    src/gpuMonitor.cpp
    src/perfPipeline.cpp
)
```

并在每个新增 `.cpp/.cu` 的 Task 中把 `CMakeLists.txt` 列入“涉及文件”。

---

### 🟠 High — `runPerformanceTest` 返回值不足，最终报告拿不到 sanity detections / manifest / 环境上下文

**位置**: Task 12 `ReportWriter::writeMarkdown`，Task 13 `runPerformanceTest`

**问题**: Task 12 的报告接口需要：

```cpp
void writeMarkdown(
    const std::vector<RunMetrics>& runs,
    const ModelMetadata& metadata,
    const EngineManifest& manifest,
    const std::vector<Detection>& sanityDetections,
    const std::string& videoPath);
```

但 Task 13 只定义：

```cpp
std::vector<RunMetrics> runPerformanceTest(const PerfTestConfig& config);
```

Task 13 又说后处理线程要保存前 10 个检测结果作为 sanity detections，但这些数据没有任何返回路径。manifest 也在 pipeline 内加载/校验，`perfTestMain` 若只拿到 `vector<RunMetrics>`，无法可靠写出完整 Markdown。

**修复方案**: 增加明确的结果结构，并让 pipeline 返回完整报告上下文：

```cpp
struct PerformanceTestResult {
    std::vector<RunMetrics> runs;
    std::vector<Detection> sanityDetections;
    EngineManifest manifest;
};

PerformanceTestResult runPerformanceTest(const PerfTestConfig& config, const ModelMetadata& metadata);
```

或者让 `runPerformanceTest` 接收 output refs，但不如结构体清晰。

---

### 🟠 High — FFmpeg CUDA context 与 TensorRT/CUDA runtime context 未定义，零拷贝 GPU pointer 可能不可用

**位置**: Task 7 `VideoDecoder`，Task 13 完整 pipeline

**问题**: 计划要求 NVDEC 输出 `AV_PIX_FMT_CUDA`，然后 CUDA kernel 直接读取 `AVFrame::data` 指针，再写入 TensorRT input device buffer。这条路径要求 FFmpeg CUDA hw device context、CUDA runtime kernel、TensorRT execution context 处在兼容的 CUDA context 中。

计划没有规定：
- FFmpeg 是否使用 primary CUDA context；
- 是否需要 `cuCtxPushCurrent` / `cuCtxPopCurrent`；
- TensorRT 创建 runtime/context 时当前 CUDA context 是哪个；
- CUDA runtime API 与 FFmpeg driver API context 如何对齐。

如果 context 不一致，常见后果是 kernel 读 FFmpeg frame pointer 时报 `invalid device pointer` / `invalid resource handle`，或者 TensorRT 与预处理 stream 不在同一上下文。

**修复方案**: 在 Task 7/13 增加硬性实现约束。例如：

```plain
- FFmpeg CUDA hw device 必须使用 device 0 的 primary context，或在所有读取 AV_PIX_FMT_CUDA frame 的 CUDA kernel / TensorRT 调用前确保 FFmpeg CUDA context 为 current context。
- VideoDecoder::open() debug 输出 CUDA context 策略。
- perf pipeline 初始化顺序必须先固定 CUDA device，再创建 FFmpeg hw device 与 TensorRT runtime。
- 若无法确认 context 一致，decodeOnly 可以通过，但完整 pipeline 必须直接失败并输出 CUDA context mismatch。
```

具体实现可选：使用 FFmpeg CUDA device option `primary_ctx=1`（若当前 FFmpeg 支持），或保存 `AVCUDADeviceContext::cuda_ctx` 并在调用 CUDA/TensorRT 前显式 push current。

---

### 🟠 High — CLI 模式验证不明确，`--selfCheck` / `--decodeOnly` / `--inferOnly` / `--postOnly` 容易互相冲突

**位置**: Task 1 参数解析，Task 4/6/7/9/10/12 验证命令

**问题**: 计划列出了很多参数，但没有定义不同模式下哪些参数必填、哪些可以省略、多个模式能否同时出现。当前验证命令存在这些隐含冲突：

- Task 1: `./build/modelTool --selfCheck --debug` 不传 `--onnx/--metadata/--calibDir/--engineDir`，必须允许；
- Task 3: `--selfCheck` 加 `--metadata`，期望额外校验 metadata；
- Task 4: `--selfCheck` 加 `--calibDir/--engineDir`，期望只做 calibrator 自检，不构建 engine；
- Task 6: `--decodeOnly` 在 decoder 未实现前还要求 app 层接受；
- `--decodeOnly --inferOnly --postOnly` 是否允许同时传，没有定义。

如果实现者按“正常运行必填所有参数”的方式校验，多个计划中的验证命令会失败；如果完全不校验，又会导致正式运行缺参时晚失败。

**修复方案**: 在 Task 1 增加模式矩阵：

```plain
modelTool:
- --selfCheck only: 只检查依赖路径，不要求 onnx/metadata/calibDir/engineDir
- --selfCheck + --metadata: 额外读取并校验 metadata
- --selfCheck + --calibDir: 额外执行 calibrator scan/preprocess self check
- normal build: 必须提供 onnx、metadata、calibDir、engineDir

perfTest:
- --selfCheck: 依赖/队列/NVML/report writer sample 自检，metadata 有则额外校验
- --decodeOnly: 必须提供 video，可不要求 engine 完整可用
- --inferOnly: 必须提供 metadata、engineDir，默认只跑 batchMin-batchMax
- --postOnly: 必须提供 metadata，可不要求 video/engineDir
- normal run: 必须提供 video、engineDir、metadata
- decodeOnly/inferOnly/postOnly 三者互斥，最多只能出现一个
```

---

### 🟠 High — 最终报告所需环境/方法字段没有数据来源

**位置**: Task 12 `ReportWriter`，Task 14 Markdown 总览和结论

**问题**: recipe 要求 Markdown 包含 GPU、Driver/CUDA/TensorRT/FFmpeg/OpenCV 版本、视频路径、模型路径、SHA、标定数据路径、engine 列表、后处理阈值、计时边界等。当前 `writeMarkdown` 入参只有 runs、metadata、manifest、sanityDetections、videoPath。

缺失数据包括：
- 后处理阈值：`confThreshold/nmsIouThreshold/maxDetections`；
- 标定数据路径；
- GPU name / driver version；
- FFmpeg/OpenCV 版本；
- 测试命令或 maxFrames/runs/warmupBatches；
- decodeOnly/inferOnly 不是正式测试时如何避免污染正式报告。

**修复方案**: 增加 `ReportContext` 或直接把 `PerfTestConfig`、`EnvironmentInfo` 传给 writer：

```cpp
struct EnvironmentInfo {
    std::string gpuName;
    std::string driverVersion;
    std::string cudaRuntimeVersion;
    std::string tensorRtVersion;
    std::string ffmpegVersion;
    std::string opencvVersion;
};

struct ReportContext {
    PerfTestConfig config;
    EnvironmentInfo environment;
    std::string calibrationDir;
};

void writeMarkdown(
    const std::vector<RunMetrics>& runs,
    const ModelMetadata& metadata,
    const EngineManifest& manifest,
    const std::vector<Detection>& sanityDetections,
    const ReportContext& context);
```

---

### 🟡 Medium — `EngineManifest` 结构比 recipe 要求少，后续无法强校验旧 engine

**位置**: Task 3 `EngineManifest`，Task 5 manifest 写出

**问题**: recipe 要求 manifest 记录模型路径、模型 SHA256、ONNX input/output 信息、输入尺寸、batch 列表、engine 文件列表、TensorRT 版本、CUDA 版本、calibration cache 路径、构建时间。Task 3 的结构缺少 `modelPath`、`inputName`、`outputName`、`inputWidth/inputHeight`、`buildTime` 等字段。

这会削弱 `perfTest` 对“engine 是否和当前 metadata 匹配”的校验能力。

**修复方案**: 扩展结构：

```cpp
struct EngineManifest {
    std::string modelPath;
    std::string modelSha256;
    std::string onnxPath;
    std::string metadataPath;
    std::string inputName;
    std::string outputName;
    int inputWidth;
    int inputHeight;
    std::string inputLayout;
    std::string tensorRtVersion;
    std::string cudaVersion;
    std::string calibrationCachePath;
    std::string buildTimeUtc;
    std::vector<EngineManifestEntry> engines;
};
```

---

### 🟡 Medium — 缺少 `perfPipeline.h` 或等价声明，`perfTestMain.cpp` 调用 pipeline 不干净

**位置**: 文件结构 / Task 13

**问题**: 文件结构中只有 `src/perfPipeline.cpp`，没有 `include/perfPipeline.h`。但 `perfTestMain.cpp` 需要调用 `runPerformanceTest`。如果只在 `.cpp` 内定义函数，要么需要在 main 里手写 forward declaration，要么出现接口分散。

**修复方案**: 增加：

```plain
include/perfPipeline.h — 声明 PerformanceTestResult 与 runPerformanceTest
```

并在 Task 13 的“涉及文件”中加入该 header。

---

### 🟡 Medium — `BoundedQueue` 的 debug 日志要求与 API 不匹配

**位置**: Task 8 `BoundedQueue<T>`

**问题**: Task 8 要求 push/pop debug 输出“队列名、元素类型、size、closed 状态”，但构造函数只有：

```cpp
explicit BoundedQueue(size_t capacity);
```

没有队列名、debug 开关，也没有 element type 的可控字符串。Task 13 又按 `BoundedQueue<GpuFrame>` 容量创建队列，不传 debug/name。

**修复方案**: 修改 API：

```cpp
explicit BoundedQueue(size_t capacity, std::string name, bool debug);
```

或保留简单构造函数，再提供：

```cpp
void setDebugName(std::string name);
void setDebugEnabled(bool enabled);
```

---

### 🟡 Medium — Task 6 验证依赖 Task 7，但完成标志又要求当前 Task 验证 letterbox

**位置**: Task 6 运行验证

**问题**: Task 6 要求 CUDA 文件编译并验证当前视频首帧 `scale=0.25,padX=0,padY=140`，但 Task 7 才实现解码器。Task 6 的验证预期写成“如果 videoDecoder 尚未实现，输出 app 层 decodeOnly accepted；Task 7 完成后同一命令必须输出...”，这让 Task 6 的完成标准变得不严格。

**修复方案**: Task 6 应该增加独立自检，不依赖 decoder：

```bash
$ ./build/perfTest --selfCheck --debug
# 预期：输出 computeLetterboxParams(2560,1440,640,640)=scale=0.25,resizedWidth=640,resizedHeight=360,padX=0,padY=140
```

Task 7 再验证真实视频首帧。

---

### 🟡 Medium — CPU 标定预处理与 GPU 预处理的 bilinear 坐标规则没有锁死

**位置**: Task 4 CPU 预处理，Task 6 GPU 预处理

**问题**: Task 4 用 OpenCV `cv::resize(INTER_LINEAR)`，Task 6 要求 CUDA bilinear。但 CUDA kernel 没有指定 OpenCV 兼容的 half-pixel 坐标映射。实现者如果用 `srcX = dstX / scale`，会和 OpenCV 默认 resize 产生系统性偏差。

这不一定影响纯性能计时，但会影响 INT8 calibration 与真实推理输入的一致性，可能导致检测 sanity check 变差。

**修复方案**: 在 Task 6 明确 OpenCV-like 映射：

```plain
srcX = (resizedX + 0.5f) / scale - 0.5f
srcY = (resizedY + 0.5f) / scale - 0.5f
```

并说明边界 clamp 规则，以及 UV plane 的采样方式。

---

### 🟡 Medium — CUDA event timer 与 pinned host buffer 被引用但没有接口定义

**位置**: Task 6 / Task 9 `cudaUtils.*`

**问题**: Task 9 要求分配 pinned host output buffer，Task 6/13 要求用 CUDA event 统计 preprocess/inference/outputCopy，但 `cudaUtils` 只在 Task 4 明确定义了 `DeviceBuffer`。后续没有给出 `PinnedHostBuffer`、`CudaEventTimer` 的接口。

**修复方案**: 在 Task 9 或更早补充接口，例如：

```cpp
class PinnedHostBuffer {
public:
    PinnedHostBuffer();
    explicit PinnedHostBuffer(size_t bytes);
    ~PinnedHostBuffer();
    void allocate(size_t bytes);
    void* data();
    const void* data() const;
    size_t sizeBytes() const;
};

class CudaEventTimer {
public:
    CudaEventTimer();
    ~CudaEventTimer();
    void start(cudaStream_t stream);
    float stop(cudaStream_t stream);
};
```

---

### 🟡 Medium — NVML self-check 可能因为采样间隔 200ms 导致 0 样本

**位置**: Task 11 `GpuMonitor` 自检

**问题**: 采样线程以 200ms 间隔采样，self-check 如果 start 后很快 stop，可能拿不到任何样本，导致样本数为 0 抛异常。计划预期 `perfTest --selfCheck --debug` 至少输出 1 个 sample，但没有规定等待或立即采样。

**修复方案**: 在 `GpuMonitor::start()` 立即采一次，或者 self-check 中 sleep 250-500ms 再 stop。

---

### 🟡 Medium — FFmpeg 解码没有明确 flush，完整视频末尾帧可能丢失

**位置**: Task 7 `VideoDecoder::readFrame`

**问题**: `readFrame()` 只描述读取 packet/frame，没有明确 EOF 后向 decoder 发送 null packet 并 drain delayed frames。HEVC 解码通常可能有延迟帧。若不 flush，完整视频 frameCount 可能少于真实帧数。

**修复方案**: 在 Task 7 增加：

```plain
- av_read_frame 返回 EOF 后必须 avcodec_send_packet(codecCtx, nullptr) flush decoder。
- readFrame 在 drain 完所有 receive_frame 输出后才返回 false。
```

---

### 🟡 Medium — 文件职责表中 `metadata.*` 与后续 `metrics.*` 职责有冲突

**位置**: 文件职责表，Task 11/12

**问题**: 文件职责表写 `metadata.*` 负责 “metadata、engine manifest、配置结构体和 metrics 结构体定义”，但后续 Task 11/12 又由 `metrics.h/.cpp` 定义 `GpuMetricsSummary`、`RunMetrics`。这会让实现者不知道 metrics 类型到底放在哪里。

**修复方案**: 文件职责表改成：

```plain
metadata.*: ModelMetadata、EngineManifest 和固定模型常量
metrics.*: GpuMetricsSummary、RunMetrics、summary/grouping/finalize
appConfig.*: CLI config 结构体与参数解析
```

---

### 🔵 Low — `Detection::frameId` 类型与上游 `frameId` 不一致

**位置**: Task 8 `Detection` / `BatchResult`

**问题**: `GpuFrame.frameId` 和 `BatchResult.frameIds` 是 `int64_t`，但 `Detection.frameId` 是 `int`。当前 45k 帧视频不会溢出，但类型不一致没有必要。

**修复方案**:

```cpp
struct Detection {
    int64_t frameId;
    int classId;
    float confidence;
    float x1;
    float y1;
    float x2;
    float y2;
};
```

---

### 🔵 Low — `BatchResult::eof` 与队列 close 机制重复，语义容易分裂

**位置**: Task 8 `BatchResult`，Task 13 队列关闭流程

**问题**: Task 8 给 `BatchResult` 加了 `bool eof`，但 Task 13 用 `batchResultQueue.close()` 表示结束，没有描述推送 EOF result。两套 EOF 机制同时存在会让实现者分裂。

**修复方案**: 二选一：
- 保留队列 close：删除 `BatchResult::eof`；
- 保留 EOF result：明确后处理线程以 `eof == true` 退出，不依赖 close 作为正常 EOF。

当前更推荐只保留队列 close。

---

### 🔵 Low — logger 未要求线程安全，debug 日志可能交错

**位置**: Task 1 `logger`，Task 13 多线程 pipeline

**问题**: Task 13 有解码、推理、后处理、NVML 多线程同时写 debug 日志。Task 1 的 logger 没有要求 mutex 保护，输出可能交错，影响排错。

**修复方案**: 在 `logger.cpp` 内部用 `std::mutex` 包住 stdout/stderr 写入。

---

### 优点记录

- 总体分层清晰：导出、metadata、calibrator、engine builder、decoder、preprocess、infer、postprocess、monitor、report 都拆开了，职责边界基本合理。
- 关键模型事实锁得很明确：`output0 [B,7,8400]`、3 类、无 objectness、class-aware NMS、letterbox 坐标还原都写清楚了。
- 验证节奏是对的：先 batch1 打通，再 batch1-8；先 100 帧短跑，再完整视频 3 次。
- `--debug` 控制详细日志的要求贯穿全计划，符合后续排错需要。

---

### 修复优先级建议

1. **先补 CLI 模式矩阵与 CMake source 管理**：否则执行到中段会频繁遇到“命令该不该要求某参数”和“源文件没编进去”的低级阻塞。
2. **补 pipeline/report 的结果结构与 ReportContext**：否则最终无法生成满足 recipe 的 Markdown。
3. **明确 CUDA context 策略**：这是 NVDEC GPU frame 直连 CUDA kernel/TensorRT 的关键风险，必须在实现前锁定。
4. **补 manifest 字段和 perfPipeline header**：这是 metadata/engine 防误用与编译接口稳定性的基础。
5. **补 preprocessing 精确规则与 Task 6 自检**：保证 calibration 与 runtime 输入一致，并让每个 Task 的完成标志独立可靠。
