# YOLOv8 TensorRT INT8 Batch Performance 实现计划

> **面向智能体工作者：** 必需子技能：使用 subagent-driven-development（推荐）或 executing-plans 来逐任务实现此计划。步骤使用复选框（`- [ ]`）语法进行追踪。

**目标：** 构建一个 C++/CUDA 性能测试工具链，在 RTX 3090 上对 `models/best.pt` 导出的 YOLOv8 TensorRT INT8 engine 执行 batch 1-8 的完整视频性能测试并输出 Markdown 与 CSV 报告。

**架构：** Python 只负责 `.pt -> ONNX + metadata`，C++ `modelTool` 负责 TensorRT INT8 标定与 batch engine 构建，C++ `perfTest` 负责 FFmpeg/NVDEC 解码、CUDA GPU 预处理、TensorRT 推理、CPU 后处理、NVML 采样和报告输出。运行时采用 1 个解码线程、1 个推理线程、1 个后处理线程、1 个 NVML 采样线程，通过有界队列串联。

**技术栈：** C++17、CUDA 12.6、TensorRT 10.7、FFmpeg 7.1、OpenCV 4.14、NVML、nlohmann/json、Python 3.10、Ultralytics 8.3.109、ONNX 1.20。

---

## 全局实施规则

- 所有新建代码文件必须使用小驼峰命名。
- 所有新建代码文件必须包含文件头，作者为 `wilbur`，初始版本 `1.0`，日期为 `2026-06-27`，Description 写清文件职责。
- Python 代码使用三引号文件头，C++/CUDA/header/CMake 使用块注释文件头。
- 本计划不使用任何测试框架。验证只通过构建、命令运行和关键输出检查完成。
- 本计划不包含任何 Git 操作。
- 用户已选择“需要更详细的打印输出”。所有详细日志必须由 `--debug` 控制。
- 不传 `--debug` 时，命令只打印阶段开始、阶段成功、明确错误和报告路径。
- 传入 `--debug` 时，关键路径每一步都输出状态，包括参数解析、依赖路径、metadata 字段、TensorRT tensor shape、FFmpeg frame 格式、队列推送取出、每个 run 的阶段耗时、NVML 样本统计。
- Python 环境使用 recipe 已确认的 `/home/Disk-6T/miniconda3/envs/AISentinel/bin/python`，不新建 Python 环境。
- C++ 源文件使用 `CMakeLists.txt` 显式列表管理，禁止 `file(GLOB)` 自动发现（见 Task 1）。每个新增 `.cpp`/`.cu` 的 Task 必须把对应文件追加进所属源变量，并在该 Task 的“涉及文件”中列出 `CMakeLists.txt`，否则该 Task 的构建验证会因新源文件未编入而失败。

## 文件结构与职责

实现后项目结构如下：

```plain
performanceAnalysis/
├── CMakeLists.txt
├── cmake/
│   └── findNvml.cmake
├── docs/
│   ├── recipe/
│   │   └── 20260626_yoloTrtPerformance_recipe.md
│   └── flare/
│       └── 20260627_yoloTrtPerformance.md
├── include/
│   ├── appConfig.h
│   ├── boundedQueue.h
│   ├── cudaUtils.h
│   ├── engineBuilder.h
│   ├── frameTypes.h
│   ├── gpuMonitor.h
│   ├── gpuPreprocess.h
│   ├── int8Calibrator.h
│   ├── inferRunner.h
│   ├── jsonUtils.h
│   ├── logger.h
│   ├── metadata.h
│   ├── metrics.h
│   ├── perfPipeline.h
│   ├── postProcessor.h
│   ├── reportWriter.h
│   └── videoDecoder.h
├── models/
│   ├── best.pt
│   ├── best.onnx
│   └── best.metadata.json
├── scripts/
│   └── exportOnnx.py
├── src/
│   ├── appConfig.cpp
│   ├── cudaUtils.cpp
│   ├── engineBuilder.cpp
│   ├── gpuMonitor.cpp
│   ├── gpuPreprocess.cu
│   ├── int8Calibrator.cpp
│   ├── inferRunner.cpp
│   ├── jsonUtils.cpp
│   ├── logger.cpp
│   ├── metrics.cpp
│   ├── modelToolMain.cpp
│   ├── perfPipeline.cpp
│   ├── perfTestMain.cpp
│   ├── postProcessor.cpp
│   ├── reportWriter.cpp
│   └── videoDecoder.cpp
├── engines/
│   ├── batch1.int8.engine
│   ├── batch2.int8.engine
│   ├── batch3.int8.engine
│   ├── batch4.int8.engine
│   ├── batch5.int8.engine
│   ├── batch6.int8.engine
│   ├── batch7.int8.engine
│   ├── batch8.int8.engine
│   ├── best.640x640.int8.calib.cache
│   └── engineManifest.json
├── reports/
│   ├── performanceReport.md
│   └── metrics.csv
└── build/
```

职责边界：

| 文件 | 职责 |
|---|---|
| `logger.*` | 全局日志、`--debug` 控制、错误输出格式 |
| `appConfig.*` | `modelTool` 与 `perfTest` 命令行参数解析和参数合法性验证 |
| `metadata.*` | `ModelMetadata`、`EngineManifest`、`EnvironmentInfo` 结构体与固定模型常量定义 |
| `jsonUtils.*` | nlohmann/json 读写、metadata 校验、manifest 校验 |
| `cudaUtils.*` | CUDA error check、CUDA event timer、device buffer 与 pinned host buffer RAII |
| `gpuPreprocess.*` | NV12 full-range BT.709 到 RGB、letterbox、normalize、NCHW CUDA kernel |
| `int8Calibrator.*` | TensorRT INT8 calibrator、OpenCV 标定图片读取与 CPU 预处理 |
| `engineBuilder.*` | TensorRT ONNX parser、optimization profile、INT8 engine 构建和 manifest 写出 |
| `videoDecoder.*` | FFmpeg CUDA/NVDEC 解码、格式验证、`GpuFrame` 生成 |
| `boundedQueue.h` | 有界阻塞队列，支持 EOF 和异常关闭 |
| `frameTypes.h` | `GpuFrame`、`BatchInput`、`BatchResult`、检测结构体定义 |
| `inferRunner.*` | TensorRT runtime、shape 校验、warm-up、推理、D2H copy |
| `postProcessor.*` | `output0 [B,7,8400]` 解析、阈值、坐标还原、class-aware NMS |
| `gpuMonitor.*` | NVML 采样线程和 GPU 指标聚合 |
| `metrics.*` | `GpuMetricsSummary`、`RunMetrics` 结构体与汇总/分组/CSV 行格式 |
| `reportWriter.*` | Markdown 与 CSV 报告写出 |
| `modelToolMain.cpp` | `modelTool` CLI 入口 |
| `perfTestMain.cpp` | `perfTest` CLI 入口 |
| `perfPipeline.*` | 解码、推理、后处理、监控线程编排与结果聚合（`PerformanceTestResult`） |

---

### Task 1: 工程骨架、CMake、日志和命令行基础

**目标：** `modelTool` 与 `perfTest` 能完成参数解析、自检依赖路径、打印 debug 级详细日志，并在当前机器上成功编译。

**涉及的文件：**

- `CMakeLists.txt` — 定义 C++17/CUDA 工程、依赖路径和两个可执行目标。
- `cmake/findNvml.cmake` — 查找 NVML header 与 lib。
- `include/logger.h` / `src/logger.cpp` — 全局日志。
- `include/appConfig.h` / `src/appConfig.cpp` — 参数解析。
- `include/metadata.h` — 基础常量与配置结构体。
- `src/modelToolMain.cpp` — `modelTool` 初始入口。
- `src/perfTestMain.cpp` — `perfTest` 初始入口。

------

- [ ] Step 1 — 实现

创建基础设施，要求如下：

1. `CMakeLists.txt` 必须：
   - `cmake_minimum_required(VERSION 3.24)`。
   - `project(performanceAnalysis LANGUAGES CXX CUDA)`。
   - `set(CMAKE_CXX_STANDARD 17)`。
   - `set(CMAKE_CUDA_STANDARD 17)`。
   - 默认 `TensorRT_ROOT=/home/Disk-6T/tensorrt`。
   - 默认 `OpenCV_DIR=/home/Disk-6T/opencv/build`。
   - 默认 `CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.6`。
   - 使用 `PKG_CONFIG_PATH=/usr/local/ffmpeg7/lib/pkgconfig` 查找 FFmpeg。
   - include `/usr/local/include` 以使用 `/usr/local/include/nlohmann/json.hpp`。
   - 链接 TensorRT：`nvinfer`、`nvonnxparser`。
   - 链接 FFmpeg：`avformat`、`avcodec`、`avutil`。
   - 链接 OpenCV：`opencv_core`、`opencv_imgcodecs`、`opencv_imgproc`。
   - 链接 CUDA runtime 和 NVML。
   - 设置 FFmpeg 与 TensorRT rpath：`/usr/local/ffmpeg7/lib`、`/home/Disk-6T/tensorrt/targets/x86_64-linux-gnu/lib`。
   - 使用显式源文件列表，禁止 `file(GLOB)`。定义 CMake 变量管理源文件：`COMMON_SOURCES`（两个可执行目标共享）、`MODELTOOL_SOURCES`、`PERFTEST_SOURCES`。`modelTool = COMMON_SOURCES + MODELTOOL_SOURCES`，`perfTest = COMMON_SOURCES + PERFTEST_SOURCES`。
   - Task 1 阶段各变量只含已实现文件（`logger.cpp`、`appConfig.cpp`、`modelToolMain.cpp`、`perfTestMain.cpp`）。最终各变量内容为：
     - `COMMON_SOURCES`：`logger.cpp`、`appConfig.cpp`、`jsonUtils.cpp`、`cudaUtils.cpp`。
     - `MODELTOOL_SOURCES`：`int8Calibrator.cpp`、`engineBuilder.cpp`、`modelToolMain.cpp`。
     - `PERFTEST_SOURCES`：`gpuPreprocess.cu`、`videoDecoder.cpp`、`inferRunner.cpp`、`postProcessor.cpp`、`gpuMonitor.cpp`、`metrics.cpp`、`reportWriter.cpp`、`perfPipeline.cpp`、`perfTestMain.cpp`。
   - 后续每个实现新 `.cpp`/`.cu` 的 Task 必须把文件追加进所属源变量，并在该 Task 的“涉及文件”中列出 `CMakeLists.txt`。

2. `logger` 必须提供这些函数：

```cpp
void initLogger(bool debugEnabled);
bool isDebugEnabled();
void logInfo(const std::string& message);
void logDebug(const std::string& message);
void logWarn(const std::string& message);
void logError(const std::string& message);
```

输出规则：

```plain
logInfo  -> [INFO] message
logDebug -> 仅 debug 开启时输出 [DEBUG] message
logWarn  -> [WARN] message
logError -> stderr 输出 [ERROR] message
```

   所有日志函数必须线程安全：内部用互斥量串行化整条日志输出，保证解码/推理/后处理/NVML 多线程同时调用时日志不交错。

3. `appConfig` 必须支持这些参数：

`modelTool`：

```plain
--onnx <path>
--metadata <path>
--calibDir <path>
--engineDir <path>
--batchMin <int，默认 1>
--batchMax <int，默认 8>
--selfCheck
--debug
--help
```

`perfTest`：

```plain
--video <path>
--engineDir <path>
--metadata <path>
--batchMin <int，默认 1>
--batchMax <int，默认 8>
--runs <int，默认 3>
--maxFrames <int，默认 0>
--warmupBatches <int，默认 10>
--confThreshold <float，默认 0.25>
--nmsIouThreshold <float，默认 0.45>
--maxDetections <int，默认 300>
--reportDir <path，默认 reports>
--decodeOnly
--inferOnly
--postOnly
--selfCheck
--debug
--help
```

   `appConfig.h` 必须定义 `ModelToolConfig` 与 `PerfTestConfig` 结构，分别包含上述全部参数字段（含 `selfCheck`、`debug`、`decodeOnly`、`inferOnly`、`postOnly` 布尔标志）。`PerfTestConfig` 由 `perfTestMain` 解析后整体传给 `runPerformanceTest`，供 Task 12 `ReportContext` 与 Task 13 pipeline 使用。

4. 参数验证必须在入口处完成：
   - `batchMin >= 1`。
   - `batchMax <= 8`。
   - `batchMin <= batchMax`。
   - `runs >= 1`。
   - `maxFrames >= 0`。
   - `warmupBatches >= 0`。
   - `0 < confThreshold < 1`。
   - `0 < nmsIouThreshold < 1`。
   - `maxDetections >= 1`。

5. 运行模式与必填参数必须按以下矩阵判定（`decodeOnly`、`inferOnly`、`postOnly` 三者互斥，最多出现一个；可与 `selfCheck` 叠加，但 `selfCheck` 优先执行自检）：

   `modelTool`：
   - 仅 `--selfCheck`：只检查依赖路径，不要求 `onnx/metadata/calibDir/engineDir`。
   - `--selfCheck` + `--metadata`：额外读取并校验 metadata。
   - `--selfCheck` + `--calibDir`：额外执行 calibrator 图片扫描与预处理自检，不构建 engine。
   - 正常构建：必须提供 `onnx`、`metadata`、`calibDir`、`engineDir`。

   `perfTest`：
   - 仅 `--selfCheck`：依赖、队列、NVML、report writer sample 自检；提供 `metadata` 则额外校验。
   - `--decodeOnly`：必须提供 `video`，不要求 `engineDir` 中 engine 可用。
   - `--inferOnly`：必须提供 `metadata`、`engineDir`；按 `batchMin-batchMax` 加载对应 engine。
   - `--postOnly`：必须提供 `metadata`，不要求 `video`、`engineDir`。
   - 正式 run：必须提供 `video`、`engineDir`、`metadata`。

6. `--selfCheck` 初始阶段必须检查并打印：

```plain
TensorRT_ROOT=/home/Disk-6T/tensorrt
TensorRT include exists
TensorRT lib exists
FFmpeg root exists
FFmpeg pkg-config exists
OpenCV_DIR exists
CUDA root exists
NVML header exists
NVML lib exists
```

7. 详细打印要求：
   - `--debug` 时打印完整 argv、解析后的所有参数、判定出的运行模式、每个依赖路径的存在性。
   - 不传 `--debug` 时只打印自检成功或失败。

------

- [ ] Step 2 — 运行验证

```bash
$ PKG_CONFIG_PATH=/usr/local/ffmpeg7/lib/pkgconfig cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DTensorRT_ROOT=/home/Disk-6T/tensorrt \
  -DOpenCV_DIR=/home/Disk-6T/opencv/build \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.6
# 预期：配置成功，输出找到 TensorRT、FFmpeg、OpenCV、CUDA、NVML

$ cmake --build build -j$(nproc)
# 预期：modelTool 与 perfTest 编译成功

$ ./build/modelTool --selfCheck --debug
# 预期：输出 [DEBUG] argv，输出全部依赖路径，最后输出 [INFO] Self check passed

$ ./build/perfTest --selfCheck --debug
# 预期：输出 [DEBUG] argv，输出全部依赖路径，最后输出 [INFO] Self check passed
```

✅ **完成的标志：** 两个可执行文件编译成功，两个 `--selfCheck --debug` 命令运行无异常并输出依赖自检成功。

------

### Task 2: Python ONNX 导出与 metadata 生成

**目标：** 使用已确认 Python 环境从 `models/best.pt` 导出 `models/best.onnx` 和 `models/best.metadata.json`，并严格校验模型事实。

**涉及的文件：**

- `scripts/exportOnnx.py` — YOLOv8 模型导出与 metadata 写出。

------

- [ ] Step 1 — 实现

实现 `scripts/exportOnnx.py`，要求如下：

1. 文件头使用 Python 三引号，Description 写明负责 YOLOv8 ONNX 导出与 metadata 生成。
2. 参数：

```plain
--model <path，必填>
--output <path，必填>
--metadata <path，必填>
--imgSize <int，必填>
--debug
```

3. 使用 Ultralytics `YOLO(modelPath)` 读取 `.pt`。
4. 校验：
   - `task == detect`。
   - `imgSize == 640`。
   - `names == {0: "fullBody", 1: "head", 2: "upperBody"}`。
   - `stride == [8, 16, 32]`。
   - 模型 forward 的 dummy input `torch.zeros(1, 3, 640, 640)` 输出第一个 tensor shape 为 `[1, 7, 8400]`。
5. 导出 ONNX 参数必须固定：

```plain
format=onnx
imgsz=640
dynamic=True
nms=False
simplify=True
opset=12
```

6. 导出后用 `onnx` 读取 graph 并校验：
   - input 名称为 `images`。
   - input shape 为 `[batch, 3, height, width]`。
   - output 名称为 `output0`。
   - output rank 为 3。
   - output 第 2 维为 7。
   - graph 不包含 `NonMaxSuppression` 节点。
7. 使用 `onnxruntime` 执行 zero input，校验输出 shape 为 `[1, 7, 8400]`，无 NaN，无 Inf。
8. 计算 `models/best.pt` SHA256。
9. 写出 `models/best.metadata.json`，字段与 recipe 完全一致。
10. `--debug` 时打印：
    - Python 版本。
    - ultralytics、torch、onnx、onnxruntime 版本。
    - 模型 names、stride、imgsz。
    - ONNX input/output shape。
    - metadata 写出路径。

------

- [ ] Step 2 — 运行验证

```bash
$ /home/Disk-6T/miniconda3/envs/AISentinel/bin/python scripts/exportOnnx.py \
  --model models/best.pt \
  --output models/best.onnx \
  --metadata models/best.metadata.json \
  --imgSize 640 \
  --debug
# 预期：运行无异常，输出导出成功，输出 ONNX input=images，output=output0，shape=[1,7,8400]

$ /home/Disk-6T/miniconda3/envs/AISentinel/bin/python - <<'PY'
import json
with open('models/best.metadata.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
print(data['modelSha256'])
print(data['inputWidth'], data['inputHeight'])
print(data['classNames'])
print(data['outputShapeFor640'])
PY
# 预期：第一行为 bc686d5ef4528553f8ae8dd10b53e89cb56f6bdbddd02bd1c1b61325a93ad4c3
# 预期：第二行为 640 640
# 预期：第三行为 ['fullBody', 'head', 'upperBody']
# 预期：第四行为 [1, 7, 8400]
```

✅ **完成的标志：** `models/best.onnx` 与 `models/best.metadata.json` 存在，metadata 字段与 recipe 已确认事实一致。

------

### Task 3: C++ metadata、manifest、JSON 与环境校验

**目标：** `modelTool` 与 `perfTest` 能读取 metadata，校验固定模型事实，并能写出和读取 engine manifest。

**涉及的文件：**

- `include/metadata.h` — metadata、manifest、环境信息结构体。
- `include/jsonUtils.h` / `src/jsonUtils.cpp` — JSON 读写与校验。
- `src/modelToolMain.cpp` — 增加 metadata 读取自检。
- `src/perfTestMain.cpp` — 增加 metadata 读取自检。

------

- [ ] Step 1 — 实现

1. `metadata.h` 定义这些常量：

```cpp
constexpr int modelInputWidth = 640;
constexpr int modelInputHeight = 640;
constexpr int modelChannelCount = 3;
constexpr int modelOutputChannels = 7;
constexpr int modelAnchorCount = 8400;
constexpr int modelClassCount = 3;
```

2. `metadata.h` 定义这些结构体：

```cpp
struct ModelMetadata {
    std::string modelPath;
    std::string onnxPath;
    std::string modelSha256;
    std::string task;
    int inputWidth;
    int inputHeight;
    std::string inputName;
    std::string inputLayout;
    std::string outputName;
    std::array<int, 3> outputShapeFor640;
    std::string boxLayout;
    int classCount;
    std::vector<std::string> classNames;
    std::vector<int> stride;
};

struct EngineManifestEntry {
    int batchSize;
    std::string enginePath;
    std::vector<int> inputShape;
    std::vector<int> outputShape;
};

struct EnvironmentInfo {
    std::string gpuName;
    std::string driverVersion;
    std::string cudaRuntimeVersion;
    std::string tensorRtVersion;
    std::string ffmpegVersion;
    std::string opencvVersion;
};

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

3. `jsonUtils` 提供函数：

```cpp
ModelMetadata loadModelMetadata(const std::string& path);
void validateModelMetadata(const ModelMetadata& metadata);
void writeEngineManifest(const std::string& path, const EngineManifest& manifest);
EngineManifest loadEngineManifest(const std::string& path);
void validateEngineManifest(const EngineManifest& manifest, const ModelMetadata& metadata, int batchMin, int batchMax);
```

4. `validateModelMetadata` 必须校验：
   - `task == detect`。
   - `inputWidth == 640`。
   - `inputHeight == 640`。
   - `inputName == images`。
   - `outputName == output0`。
   - `outputShapeFor640 == [1, 7, 8400]`。
   - `boxLayout == cxcywh`。
   - `classCount == 3`。
   - `classNames == ["fullBody", "head", "upperBody"]`。
   - `stride == [8, 16, 32]`。
5. `--debug` 时输出 metadata 的每个字段。
6. 异常统一抛出 `std::runtime_error`，入口捕获后用 `logError` 输出并返回非 0。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/modelTool \
  --metadata models/best.metadata.json \
  --selfCheck \
  --debug
# 预期：输出 metadata 全字段，输出 Model metadata validation passed

$ ./build/perfTest \
  --metadata models/best.metadata.json \
  --selfCheck \
  --debug
# 预期：输出 metadata 全字段，输出 Model metadata validation passed
```

✅ **完成的标志：** 两个入口都能读取并校验 metadata，debug 输出包含类别名、input/output 名称和 shape。

------

### Task 4: INT8 calibrator 与 CPU 标定预处理

**目标：** `modelTool` 能读取 500 张 PNG 标定图片，按 RGB letterbox 640x640、padding 114、normalize `/255.0`、NCHW float32 生成 TensorRT calibrator batch。

**涉及的文件：**

- `include/int8Calibrator.h` / `src/int8Calibrator.cpp` — INT8 calibrator。
- `include/cudaUtils.h` / `src/cudaUtils.cpp` — CUDA buffer 与错误检查。
- `src/modelToolMain.cpp` — 增加 calibrator 自检模式。

------

- [ ] Step 1 — 实现

1. `cudaUtils` 提供：

```cpp
void checkCuda(cudaError_t code, const std::string& message);
class DeviceBuffer {
public:
    DeviceBuffer();
    explicit DeviceBuffer(size_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
    void allocate(size_t bytes);
    void* data();
    const void* data() const;
    size_t sizeBytes() const;
};

class PinnedHostBuffer {
public:
    PinnedHostBuffer();
    explicit PinnedHostBuffer(size_t bytes);
    ~PinnedHostBuffer();
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;
    void allocate(size_t bytes);  // 使用 cudaMallocHost 分配锁页内存
    void* data();
    const void* data() const;
    size_t sizeBytes() const;
};

class CudaEventTimer {
public:
    CudaEventTimer();
    ~CudaEventTimer();
    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;
    void recordStart(cudaStream_t stream);
    void recordStop(cudaStream_t stream);
    float elapsedMs();  // cudaEventSynchronize(stop) 后返回 start->stop 毫秒
};
```

2. `int8Calibrator` 使用 `nvinfer1::IInt8EntropyCalibrator2`。
3. 构造参数：

```cpp
Int8Calibrator(
    std::string calibDir,
    std::string cachePath,
    int batchSize,
    int inputWidth,
    int inputHeight,
    bool debugEnabled);
```

4. 标定图片筛选：扩展名支持 `.jpg`、`.jpeg`、`.png`、`.bmp`，当前目录必须读到 500 张 PNG。
5. CPU 预处理：
   - `cv::imread(path, cv::IMREAD_COLOR)`。
   - BGR 转 RGB。
   - 计算 scale、resizedWidth、resizedHeight、padX、padY。
   - `cv::resize` 使用 `cv::INTER_LINEAR`。
   - 创建 `640x640` RGB 图，初始值为 `(114,114,114)`。
   - 将 resize 后图像复制到 padding 区域。
   - 写入 float NCHW，顺序为 R plane、G plane、B plane。
   - 每个像素除以 `255.0f`。
6. `getBatch` 每次复制一个 batch 到 device input buffer。
7. cache 文件存在时 `readCalibrationCache` 返回 cache 内容。
8. cache 文件不存在时标定完成后 `writeCalibrationCache` 写出。
9. `--debug` 时打印：
   - 标定目录。
   - 图片数量。
   - batch size。
   - 前 5 张图片路径与原始尺寸。
   - 第一个 batch 的 scale、padX、padY。
   - cache 命中或写出状态。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/modelTool \
  --metadata models/best.metadata.json \
  --calibDir /home/Disk-6T/Datasets/person_head_upbody_int8_images \
  --engineDir engines \
  --batchMin 1 \
  --batchMax 1 \
  --selfCheck \
  --debug
# 预期：输出 calibration images count=500，输出 first image size，输出 calibrator self check passed
```

✅ **完成的标志：** calibrator 能读取并预处理标定图片，debug 输出显示图片数量为 500 且无不可读图片。

------

### Task 5: TensorRT INT8 engine 构建与 manifest 写出

**目标：** `modelTool` 能从 `models/best.onnx` 构建固定 batch 的 TensorRT INT8 engine，并写出 `engineManifest.json`。

**涉及的文件：**

- `include/engineBuilder.h` / `src/engineBuilder.cpp` — TensorRT engine 构建。
- `src/modelToolMain.cpp` — 调用 engine builder。
- `include/metadata.h` / `src/jsonUtils.cpp` — manifest 字段补充。

------

- [ ] Step 1 — 实现

1. `engineBuilder` 提供：

```cpp
struct BuildOptions {
    std::string onnxPath;
    std::string metadataPath;
    std::string calibDir;
    std::string engineDir;
    int batchMin;
    int batchMax;
    bool debug;
};

EngineManifest buildEngines(const BuildOptions& options, const ModelMetadata& metadata);
```

2. TensorRT logger 使用自定义 logger，warning 和 error 必须输出，verbose 仅 `--debug` 输出。
3. 每个 batch 构建一个 optimization profile：

```plain
min = opt = max = [batchN, 3, 640, 640]
```

4. 构建配置：
   - `config->setFlag(nvinfer1::BuilderFlag::kINT8)`。
   - GPU 支持 FP16 时同时启用 `kFP16`，允许 fallback。
   - 设置 calibration profile。
   - 设置 `Int8Calibrator`。
   - workspace 使用 TensorRT 10 memory pool API，大小设为 4 GiB。
5. ONNX parser 失败时打印 parser error 列表。
6. 构建完成后序列化为：

```plain
engines/batchN.int8.engine
```

7. 构建后立刻反序列化 engine 并校验：
   - input tensor 名称为 `images`。
   - input dtype 为 float。
   - 设置 input shape `[batchN,3,640,640]` 后 output shape 为 `[batchN,7,8400]`。
8. 写出 `engines/engineManifest.json`，字段必须与 Task 3 的 `EngineManifest` 结构一致：modelPath、modelSha256、onnxPath、metadataPath、inputName、outputName、inputWidth、inputHeight、inputLayout、tensorRtVersion、cudaVersion、calibrationCachePath、buildTimeUtc（UTC ISO8601），以及每个 batch 的 engines entry（batchSize、enginePath、inputShape、outputShape）。`perfTest` 加载前据此与 metadata 比对，防止误用旧 engine。
9. `--debug` 时打印：
   - TensorRT version。
   - ONNX path。
   - batchN profile shape。
   - parser 输入输出 tensor。
   - calibration cache path。
   - engine size bytes。
   - 每个 batch 构建耗时。

------

- [ ] Step 2 — 运行验证

先构建 batch1，确认链路正确：

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/modelTool \
  --onnx models/best.onnx \
  --metadata models/best.metadata.json \
  --calibDir /home/Disk-6T/Datasets/person_head_upbody_int8_images \
  --engineDir engines \
  --batchMin 1 \
  --batchMax 1 \
  --debug
# 预期：生成 engines/batch1.int8.engine，生成 engines/engineManifest.json，输出 output shape=[1,7,8400]

$ test -f engines/batch1.int8.engine && test -f engines/engineManifest.json && echo engine_files_ok
# 预期：输出 engine_files_ok
```

再构建完整 batch 1-8：

```bash
$ ./build/modelTool \
  --onnx models/best.onnx \
  --metadata models/best.metadata.json \
  --calibDir /home/Disk-6T/Datasets/person_head_upbody_int8_images \
  --engineDir engines \
  --batchMin 1 \
  --batchMax 8 \
  --debug
# 预期：生成 batch1 到 batch8 的 int8 engine，manifest 中包含 8 个 engine entry
```

✅ **完成的标志：** `engines/batch1.int8.engine` 到 `engines/batch8.int8.engine` 均存在，manifest 校验通过。

------

### Task 6: CUDA GPU 预处理 kernel

**目标：** 实现 NV12 full-range BT.709 到 RGB、letterbox、normalize、NCHW 的 GPU 预处理，并能在 debug 模式验证当前视频首帧 letterbox 参数。

**涉及的文件：**

- `include/gpuPreprocess.h` / `src/gpuPreprocess.cu` — CUDA 预处理。
- `include/frameTypes.h` — letterbox 参数结构体。
- `include/cudaUtils.h` / `src/cudaUtils.cpp` — CUDA timer。

------

- [ ] Step 1 — 实现

1. `frameTypes.h` 定义：

```cpp
struct LetterboxParams {
    int originalWidth;
    int originalHeight;
    int inputWidth;
    int inputHeight;
    float scale;
    int resizedWidth;
    int resizedHeight;
    int padX;
    int padY;
};
```

2. `gpuPreprocess` 提供：

```cpp
LetterboxParams computeLetterboxParams(int originalWidth, int originalHeight, int inputWidth, int inputHeight);
void preprocessNv12ToNchw(
    const uint8_t* yPlane,
    const uint8_t* uvPlane,
    int srcWidth,
    int srcHeight,
    int yPitch,
    int uvPitch,
    float* dstNchw,
    int batchIndex,
    int batchSize,
    int inputWidth,
    int inputHeight,
    const LetterboxParams& params,
    cudaStream_t stream);
```

3. full-range BT.709 NV12 到 RGB 使用以下公式，输出 clamp 到 `[0,255]`：

```plain
Y = y
U = u - 128
V = v - 128
R = Y + 1.5748 * V
G = Y - 0.1873 * U - 0.4681 * V
B = Y + 1.8556 * U
```

4. letterbox 区域 padding 颜色为 `114`，写入 float 后为 `114/255.0f`。
5. resize 使用 bilinear，从目标像素映射回源 NV12 坐标。坐标映射必须与 OpenCV `INTER_LINEAR` 一致（half-pixel center）：

```plain
srcX = (dstX + 0.5f) / scale - 0.5f
srcY = (dstY + 0.5f) / scale - 0.5f
```

   结果 clamp 到 `[0, srcWidth-1]` / `[0, srcHeight-1]`。Y 与 UV 共用同一映射逻辑，UV 平面分辨率为 Y 的一半，采样 UV 时按 Y 坐标的一半取 UV 坐标，UV 同样 bilinear。这样 GPU 预处理与 Task 4 的 OpenCV `INTER_LINEAR` CPU 标定输入保持一致。
6. 输出 layout 为：

```plain
batch offset = batchIndex * 3 * 640 * 640
R plane = offset + 0 * 640 * 640
G plane = offset + 1 * 640 * 640
B plane = offset + 2 * 640 * 640
```

7. `computeLetterboxParams(2560,1440,640,640)` 必须得到：

```plain
scale=0.25
resizedWidth=640
resizedHeight=360
padX=0
padY=140
```

8. `--debug` 时推理线程每个 run 的首个 batch 打印 letterbox 参数。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest --selfCheck --debug
# 预期：输出 computeLetterboxParams(2560,1440,640,640)=scale=0.25,resizedWidth=640,resizedHeight=360,padX=0,padY=140，不依赖 videoDecoder

$ ./build/perfTest \
  --metadata models/best.metadata.json \
  --video /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 \
  --engineDir engines \
  --decodeOnly \
  --maxFrames 1 \
  --debug
# 预期：Task 7 完成后该命令输出真实首帧 scale=0.25 padX=0 padY=140
```

✅ **完成的标志：** CUDA 文件编译通过，`perfTest --selfCheck --debug` 的独立自检输出 `scale=0.25,padX=0,padY=140`，且不依赖 videoDecoder。

------

### Task 7: FFmpeg CUDA/NVDEC 视频解码

**目标：** `perfTest --decodeOnly` 能打开指定视频，使用 CUDA/NVDEC 输出 `AV_PIX_FMT_CUDA` frame，并验证 sw_format 为 NV12、full-range、BT.709。

**涉及的文件：**

- `include/videoDecoder.h` / `src/videoDecoder.cpp` — FFmpeg 解码器。
- `include/frameTypes.h` — `GpuFrame` 定义。
- `src/perfTestMain.cpp` — decodeOnly 调用。

------

- [ ] Step 1 — 实现

1. `GpuFrame` 定义：

```cpp
struct GpuFrame {
    int64_t frameId;
    int width;
    int height;
    AVPixelFormat pixelFormat;
    AVPixelFormat swFormat;
    AVColorRange colorRange;
    AVColorSpace colorSpace;
    uint8_t* data0;
    uint8_t* data1;
    int linesize0;
    int linesize1;
    std::shared_ptr<AVFrame> frameRef;
};
```

2. `VideoDecoder` 提供：

```cpp
class VideoDecoder {
public:
    VideoDecoder(std::string videoPath, int maxFrames, bool debug);
    ~VideoDecoder();
    void open();
    bool readFrame(GpuFrame& frame);
    int width() const;
    int height() const;
    double fps() const;
};
```

3. `open()` 必须：
   - `avformat_open_input`。
   - 找到 video stream。
   - 创建 CUDA hw device context，必须使用 device 0 的 primary context（FFmpeg CUDA hw device 选项 `primary_ctx=1`），保证后续 CUDA 预处理 kernel、TensorRT context 与 NVDEC 输出 frame 处于同一 CUDA context。
   - 设置 decoder `get_format` 返回 `AV_PIX_FMT_CUDA`。
   - 打开 decoder。
   - `--debug` 时打印当前 CUDA context 句柄，供 pipeline 侧比对。
4. `readFrame()` 必须：
   - 只返回 video frame。
   - 保持 `AVFrame` 引用有效，直到下游处理完成。
   - 读取 `frame->hw_frames_ctx` 中的 `AVHWFramesContext::sw_format`。
   - 验证 `frame->format == AV_PIX_FMT_CUDA`。
   - 验证 `sw_format == AV_PIX_FMT_NV12`。
   - 验证 `frame->color_range == AVCOL_RANGE_JPEG`。
   - 验证 `frame->colorspace == AVCOL_SPC_BT709`。
   - 填充 data pointer 和 linesize。
   - `av_read_frame` 返回 EOF 后必须 `avcodec_send_packet(codecCtx, nullptr)` 触发 decoder flush，并继续 `avcodec_receive_frame` 排空所有延迟帧（HEVC 可能有延迟帧），排空完成后才返回 false。
5. `--debug` 时打印：
   - FFmpeg version。
   - codec name。
   - stream width/height/fps。
   - 每个 frame 的前 5 个 frame id、format、sw_format、linesize。
   - maxFrames 截断状态。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest \
  --metadata models/best.metadata.json \
  --video /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 \
  --engineDir engines \
  --decodeOnly \
  --maxFrames 5 \
  --debug
# 预期：输出 codec=hevc，width=2560，height=1440，frame_format=cuda，sw_format=nv12，color_range=full，color_space=bt709，decodedFrames=5
```

✅ **完成的标志：** decodeOnly 成功读取 5 个 CUDA NV12 frame，并输出已确认格式信息。

------

### Task 8: 有界队列与运行时数据结构

**目标：** 解码、推理、后处理线程可以通过有界队列安全传递 `GpuFrame` 与 `BatchResult`，支持 EOF 和异常关闭。

**涉及的文件：**

- `include/boundedQueue.h` — 有界阻塞队列模板。
- `include/frameTypes.h` — `BatchResult`、检测结构体定义。
- `src/perfPipeline.cpp` — 初始队列自检。

------

- [ ] Step 1 — 实现

1. `BoundedQueue<T>` 必须提供：

```cpp
explicit BoundedQueue(size_t capacity, std::string name, bool debug);
void push(T value);
bool pop(T& value);
void close();
bool isClosed() const;
size_t size() const;
```

   构造参数 `name` 用于 debug 日志区分队列，`debug` 控制是否输出 push/pop 日志；元素类型名通过 `typeid(T).name()` 在日志中体现。

2. 行为：
   - 队列满时 `push` 阻塞。
   - 队列空时 `pop` 阻塞。
   - `close()` 后唤醒所有等待线程。
   - `close()` 后 `pop` 在队列耗尽时返回 false。
   - `close()` 后继续 `push` 抛出 `std::runtime_error`。
3. `frameTypes.h` 增加：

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

struct BatchResult {
    int batchId;
    std::vector<int64_t> frameIds;
    std::vector<LetterboxParams> letterboxParams;
    int realFrameCount;
    std::vector<float> hostOutput;
    double preprocessMs;
    double inferenceMs;
    double outputCopyMs;
};
```

   EOF 统一由 `BoundedQueue::close()` 表示，`BatchResult` 不再带 `eof` 字段；后处理线程在队列关闭且 `pop` 返回 false 后退出。
```

4. `--debug` 时队列 push/pop 输出：队列名、元素类型、size、closed 状态。为避免日志过多，只对前 5 次操作和每 1000 次操作输出。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest --selfCheck --debug
# 预期：输出 BoundedQueue self check passed，输出 push/pop/close debug 日志
```

✅ **完成的标志：** 队列自检通过，关闭行为不会死锁。

------

### Task 9: TensorRT runtime 推理 runner

**目标：** `perfTest --inferOnly` 能加载 `batch1.int8.engine`，设置 input shape，执行 zero input warm-up 和一次推理，并校验 output shape `[1,7,8400]`。

**涉及的文件：**

- `include/inferRunner.h` / `src/inferRunner.cpp` — TensorRT runtime 推理。
- `include/cudaUtils.h` / `src/cudaUtils.cpp` — CUDA event timer 与 pinned host buffer。
- `src/perfTestMain.cpp` — inferOnly 调用。

------

- [ ] Step 1 — 实现

1. `InferRunner` 提供：

```cpp
class InferRunner {
public:
    InferRunner(std::string enginePath, const ModelMetadata& metadata, int batchSize, bool debug);
    void load();
    void warmup(int warmupBatches);
    BatchResult inferDummyOnce();
    BatchResult inferBatch(const std::vector<GpuFrame>& frames, cudaStream_t stream);
    int batchSize() const;
};
```

2. `load()` 必须：
   - 读取 engine 文件。
   - 创建 TensorRT runtime。
   - deserialize engine。
   - 创建 execution context。
   - 查找 input tensor `images` 和 output tensor `output0`。
   - 设置 input shape `[batchN,3,640,640]`。
   - 查询 output shape 并校验 `[batchN,7,8400]`。
   - 分配 input device buffer、output device buffer、pinned host output buffer。
   - `setTensorAddress` 绑定 input/output。
3. `warmup()` 使用 zero-filled device input，执行 `warmupBatches` 次 `enqueueV3`，不启动 NVML，不计入正式 metrics。
4. `inferDummyOnce()` 执行一次 zero input 推理并 D2H copy，检查 host output 无 NaN、无 Inf。
5. 正式 `inferBatch()` 在 Task 13 接入 GPU 预处理。
6. `--debug` 时打印：
   - engine path 和大小。
   - TensorRT runtime version。
   - input/output tensor 名称、dtype、shape。
   - buffer bytes。
   - warm-up 每次耗时和总耗时。
   - dummy output min/max。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest \
  --metadata models/best.metadata.json \
  --engineDir engines \
  --batchMin 1 \
  --batchMax 1 \
  --runs 1 \
  --inferOnly \
  --warmupBatches 10 \
  --debug
# 预期：加载 engines/batch1.int8.engine，输出 input shape=[1,3,640,640]，output shape=[1,7,8400]，输出 warmup done，输出 dummy inference passed
```

✅ **完成的标志：** TensorRT runtime 能加载 engine、完成 warm-up 和 dummy 推理，输出 shape 校验通过。

------

### Task 10: YOLOv8 CPU 后处理

**目标：** 对 `output0 [B,7,8400]` 执行候选框解析、阈值过滤、坐标还原、class-aware NMS，并能对 dummy 或真实输出生成检测摘要。

**涉及的文件：**

- `include/postProcessor.h` / `src/postProcessor.cpp` — 后处理。
- `include/frameTypes.h` — Detection 结构体。
- `src/perfTestMain.cpp` — postOnly 调用。

------

- [ ] Step 1 — 实现

1. `PostProcessor` 提供：

```cpp
struct PostProcessOptions {
    float confThreshold;
    float nmsIouThreshold;
    int maxDetections;
    bool debug;
};

class PostProcessor {
public:
    PostProcessor(PostProcessOptions options, ModelMetadata metadata);
    std::vector<Detection> process(const BatchResult& result);
};
```

2. 解析规则：

```plain
output index = batchIndex * 7 * 8400 + channel * 8400 + anchorIndex
cx = channel 0
cy = channel 1
w  = channel 2
h  = channel 3
class scores = channels 4,5,6
confidence = max(class scores)
classId = argmax(class scores)
```

3. 坐标转换：

```plain
x1Letter = cx - w / 2
y1Letter = cy - h / 2
x2Letter = cx + w / 2
y2Letter = cy + h / 2
xOriginal = (xLetter - padX) / scale
yOriginal = (yLetter - padY) / scale
```

4. 坐标 clamp：

```plain
x in [0, originalWidth]
y in [0, originalHeight]
```

5. NMS 必须 class-aware：只对同一 classId 的候选框互相抑制。
6. 每帧最多保留 `maxDetections`。
7. 检测结果按 confidence 从高到低排序。
8. `--debug` 时打印：
   - 每个 batch 的 realFrameCount。
   - 每帧候选框数量。
   - 每帧 NMS 后检测数量。
   - 前 5 个检测框。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest \
  --metadata models/best.metadata.json \
  --postOnly \
  --confThreshold 0.25 \
  --nmsIouThreshold 0.45 \
  --maxDetections 300 \
  --debug
# 预期：构造内置 sample output，输出 postprocess self check passed，输出 class-aware nms passed，输出坐标 clamp passed
```

✅ **完成的标志：** 后处理自检通过，能够解析 `[B,7,8400]` 并输出合法检测框。

------

### Task 11: NVML GPU 采样线程

**目标：** `perfTest` 能启动 NVML 采样线程，以 200ms 间隔采集 GPU utilization、memory utilization、memory used、power、temperature，并聚合 avg/max。

**涉及的文件：**

- `include/gpuMonitor.h` / `src/gpuMonitor.cpp` — NVML 采样。
- `include/metrics.h` / `src/metrics.cpp` — GPU 指标结构体。
- `src/perfTestMain.cpp` — GPU monitor 自检。

------

- [ ] Step 1 — 实现

1. `metrics.h` 定义：

```cpp
struct GpuMetricsSummary {
    double avgGpuUtil;
    double maxGpuUtil;
    double avgMemUtil;
    double maxMemUtil;
    double avgMemUsedMb;
    double maxMemUsedMb;
    double avgPowerW;
    double maxPowerW;
    double avgTempC;
    double maxTempC;
    int sampleCount;
};
```

2. `GpuMonitor` 提供：

```cpp
class GpuMonitor {
public:
    explicit GpuMonitor(bool debug);
    void start();
    void stop();
    GpuMetricsSummary summary() const;
};
```

3. `start()`：
   - `nvmlInit_v2`。
   - 取 device 0。
   - 立即同步采集一个样本（保证 `--selfCheck` 等极短采样窗口也能拿到至少 1 个样本）。
   - 启动采样线程。
4. 采样字段：
   - `nvmlDeviceGetUtilizationRates`。
   - `nvmlDeviceGetMemoryInfo`。
   - `nvmlDeviceGetPowerUsage`，转换为 W。
   - `nvmlDeviceGetTemperature`。
5. `stop()`：
   - 通知线程停止。
   - join。
   - `nvmlShutdown`。
6. 样本数为 0 时抛出异常。
7. `--debug` 时打印每个样本。正式完整视频日志量较大，因此只打印前 10 个样本和每 50 个样本。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest --selfCheck --debug
# 预期：输出 NVML init passed，输出 GPU name=NVIDIA GeForce RTX 3090，输出至少 1 个 GPU sample，输出 sampleCount 大于 0
```

✅ **完成的标志：** NVML 初始化、采样、聚合和 shutdown 均正常，样本数大于 0。

------

### Task 12: metrics 聚合与报告写出

**目标：** 能将 run 级 metrics 写入 `reports/metrics.csv`，并生成包含环境、方法、总览、明细、sanity check 和结论的 Markdown 报告。

**涉及的文件：**

- `include/metrics.h` / `src/metrics.cpp` — RunMetrics、summary。
- `include/reportWriter.h` / `src/reportWriter.cpp` — Markdown/CSV 写出。

------

- [ ] Step 1 — 实现

1. `RunMetrics` 包含 CSV 字段中的所有值：

```cpp
struct RunMetrics {
    int batchSize;
    int runIndex;
    int frameCount;
    int batchCount;
    double initMs;
    double warmupMs;
    double endToEndMs;
    double fps;
    double avgLatencyMsPerFrame;
    double avgInferenceMsPerBatch;
    double decodeMs;
    double preprocessMs;
    double inferenceMs;
    double outputCopyMs;
    double postprocessMs;
    GpuMetricsSummary gpu;
    int detectionCount;
    int errorFrameCount;
};
```

2. `metrics.cpp` 提供：

```cpp
void finalizeRunMetrics(RunMetrics& metrics);
std::map<int, std::vector<RunMetrics>> groupByBatch(const std::vector<RunMetrics>& runs);
```

3. `finalizeRunMetrics` 计算：
   - `fps = frameCount / (endToEndMs / 1000.0)`。
   - `avgLatencyMsPerFrame = endToEndMs / frameCount`。
   - `avgInferenceMsPerBatch = inferenceMs / batchCount`。
   - frameCount、batchCount、endToEndMs 为 0 时抛出异常。
4. `ReportWriter` 提供。Markdown 所需的环境、视频、阈值、标定目录等上下文通过 `ReportContext` 传入（`EnvironmentInfo` 定义在 `metadata.h`）：

```cpp
struct ReportContext {
    std::string videoPath;
    std::string calibrationDir;
    int batchMin;
    int batchMax;
    int runs;
    int maxFrames;
    int warmupBatches;
    float confThreshold;
    float nmsIouThreshold;
    int maxDetections;
    EnvironmentInfo environment;
};

class ReportWriter {
public:
    ReportWriter(std::string reportDir, bool debug);
    void writeCsv(const std::vector<RunMetrics>& runs);
    void writeMarkdown(
        const std::vector<RunMetrics>& runs,
        const ModelMetadata& metadata,
        const EngineManifest& manifest,
        const std::vector<Detection>& sanityDetections,
        const ReportContext& context);
};
```

   Markdown “测试方法”章节必须记录 `context` 中的视频路径、batch 范围、runs、maxFrames、warmupBatches、后处理阈值和标定目录；“测试环境”章节必须记录 `context.environment` 的 GPU、driver、CUDA、TensorRT、FFmpeg、OpenCV 版本。

5. CSV header 必须与 recipe 完全一致。
6. Markdown 必须包含：
   - 测试环境。
   - 模型与数据。
   - 测试方法。
   - 总览表。
   - 分 batch 详细结果。
   - 检测结果 sanity check。
   - 结论。
7. `--debug` 时打印报告目录、CSV 行数、Markdown 表格 batch 数。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest \
  --metadata models/best.metadata.json \
  --engineDir engines \
  --reportDir reports \
  --selfCheck \
  --debug
# 预期：输出 report writer self check passed，生成 reports/metrics.csv 和 reports/performanceReport.md 的 sample 内容

$ head -n 1 reports/metrics.csv
# 预期：输出 batchSize,runIndex,frameCount,batchCount,initMs,warmupMs,endToEndMs,fps,avgLatencyMsPerFrame,avgInferenceMsPerBatch,decodeMs,preprocessMs,inferenceMs,outputCopyMs,postprocessMs,avgGpuUtil,maxGpuUtil,avgMemUtil,maxMemUtil,avgMemUsedMb,maxMemUsedMb,avgPowerW,maxPowerW,avgTempC,maxTempC,detectionCount,errorFrameCount
```

✅ **完成的标志：** CSV header 正确，Markdown 文件存在并包含全部章节标题。

------

### Task 13: 完整 perf pipeline 串联

**目标：** `perfTest` 能对指定视频短跑 100 帧，完成解码、GPU 预处理、TensorRT 推理、D2H copy、CPU 后处理、NVML 采样和报告生成。

**涉及的文件：**

- `include/perfPipeline.h` — 声明 `PerformanceTestResult` 与 `runPerformanceTest`。
- `src/perfPipeline.cpp` — 多线程流水线编排。
- `src/perfTestMain.cpp` — 正式 CLI 调用。
- `include/frameTypes.h` — 线程间数据结构补充。
- `src/inferRunner.cpp` — 接入 GPU 预处理。
- `src/videoDecoder.cpp` — 解码耗时统计。
- `src/postProcessor.cpp` — 后处理耗时统计。
- `src/reportWriter.cpp` — 写出真实报告。

------

- [ ] Step 1 — 实现

1. `include/perfPipeline.h` 声明并 `perfPipeline.cpp` 实现函数。返回完整结果，供 `perfTestMain` 写报告：

```cpp
struct PerformanceTestResult {
    std::vector<RunMetrics> runs;
    std::vector<Detection> sanityDetections;   // 后处理线程汇总的前 10 个检测
    EngineManifest manifest;                    // pipeline 内加载并校验后的 manifest
    EnvironmentInfo environment;                // 运行前采集的环境信息
};

PerformanceTestResult runPerformanceTest(
    const PerfTestConfig& config,
    const ModelMetadata& metadata);
```

2. CUDA context 初始化（整个 `runPerformanceTest` 开始时固定一次，所有 batch/run 复用，不在每个 run 重复）：
   - `cudaSetDevice(0)` 并 `cudaDeviceSynchronize`，确保 device 0 的 primary context 为 current。
   - 之后才创建 FFmpeg CUDA hw device 与 TensorRT runtime，保证 NVDEC 输出 frame、CUDA 预处理 kernel、TensorRT context 处于同一 primary context。
   - 若检测到 CUDA context 与 `VideoDecoder::open()` 报告的 context 不一致，直接失败并输出 CUDA context mismatch。
   - 采集 `EnvironmentInfo`：GPU name/driver 来自 NVML 一次性查询，CUDA runtime 版本来自 `cudaRuntimeGetVersion`，TensorRT 版本来自 runtime，FFmpeg/OpenCV 版本来自各自 API，填入 `PerformanceTestResult.environment`。
3. 每个 batch size、每个 run 的流程：
   - 加载 manifest 并校验 engine 文件存在。
   - 创建 `InferRunner`。
   - 记录 `initMs`。
   - 执行 `warmupBatches` 次 warm-up。
   - 记录 `warmupMs`。
   - 创建 `BoundedQueue<GpuFrame>`，容量 32，name=`gpuFrameQueue`，debug=config.debug。
   - 创建 `BoundedQueue<BatchResult>`，容量 8，name=`batchResultQueue`，debug=config.debug。
   - 启动 NVML 采样线程。
   - 启动解码线程。
   - 启动推理线程。
   - 启动后处理线程。
   - 等待三条业务线程结束。
   - 停止 NVML。
   - 计算 run metrics。
4. 解码线程：
   - 重新打开视频。
   - readFrame 循环到 EOF 或 `maxFrames`。
   - 每帧 push 到 `gpuFrameQueue`。
   - 统计 `decodeMs`。
   - 正常结束时 close `gpuFrameQueue`。
5. 推理线程：
   - 从 `gpuFrameQueue` 取帧。
   - 聚合 batch。
   - 尾帧不足 batch 时复制最后一帧补齐。
   - 对每个真实帧和补齐帧调用 `preprocessNv12ToNchw`。
   - 执行 TensorRT enqueue。
   - D2H copy 到 host。
   - push `BatchResult`。
   - 统计 preprocess、inference、outputCopy。
   - 输入关闭且剩余帧处理完后 close `batchResultQueue`。
6. 后处理线程：
   - pop `BatchResult`。
   - 只处理 `realFrameCount` 对应输出。
   - 汇总 detections、errorFrameCount、postprocessMs。
   - 保存前 10 个检测结果作为 sanity detections。
   - 队列关闭且 pop 返回 false 后退出。
7. 异常处理：
   - 任一线程捕获异常后记录错误。
   - close 两个队列。
   - 主线程 join 后重新抛出第一个异常。
8. `--debug` 详细日志：
   - 每个 batch size 开始和结束。
   - 每个 run 开始和结束。
   - 解码首 5 帧信息。
   - 每个 run 首个 batch 的 letterbox 参数。
   - 每个 run 首个 TensorRT output min/max。
   - 每个 run 阶段耗时。
   - 队列关闭状态。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest \
  --video /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 \
  --engineDir engines \
  --metadata models/best.metadata.json \
  --batchMin 1 \
  --batchMax 1 \
  --runs 1 \
  --maxFrames 100 \
  --warmupBatches 10 \
  --confThreshold 0.25 \
  --nmsIouThreshold 0.45 \
  --maxDetections 300 \
  --reportDir reports \
  --debug
# 预期：处理 frameCount=100，batchCount=100，生成 reports/performanceReport.md 和 reports/metrics.csv，debug 输出 scale=0.25 padX=0 padY=140，NVML sampleCount 大于 0
```

✅ **完成的标志：** 短跑 100 帧完整流水线无异常退出，报告与 CSV 生成，CSV 中 frameCount 为 100。

------

### Task 14: batch 1-8 正式测试执行能力与最终验证

**目标：** `perfTest` 能按 recipe 对 batch 1-8 每个完整视频正式跑 3 次，并输出可审阅报告。

**涉及的文件：**

- `src/perfPipeline.cpp` — batch/runs 外层循环稳定性。
- `src/reportWriter.cpp` — batch 总览与结论。
- `src/metrics.cpp` — avg/min/max 汇总。

------

- [ ] Step 1 — 实现

1. 确认 `perfPipeline` 外层循环严格按以下顺序执行：

```plain
batch 1 run 1
batch 1 run 2
batch 1 run 3
batch 2 run 1
batch 2 run 2
batch 2 run 3
batch 3 run 1
batch 3 run 2
batch 3 run 3
batch 4 run 1
batch 4 run 2
batch 4 run 3
batch 5 run 1
batch 5 run 2
batch 5 run 3
batch 6 run 1
batch 6 run 2
batch 6 run 3
batch 7 run 1
batch 7 run 2
batch 7 run 3
batch 8 run 1
batch 8 run 2
batch 8 run 3
```

2. Markdown 总览表对每个 batch 输出：
   - avg fps。
   - min fps。
   - max fps。
   - avg endToEndMs。
   - avg inferenceMs per batch。
   - avg GPU util。
   - max GPU memory used。
3. Markdown 详细结果对每个 run 输出 CSV 同等字段。
4. 结论章节自动写出：
   - 最高 avg fps 的 batch。
   - 最低 avg latency 的 batch。
   - GPU util 最高的 batch。
   - 简短说明阶段累计耗时不可相加。
5. 若某个 batch engine 缺失，程序在正式运行前失败，不允许跑一半后失败。
6. `--debug` 时正式运行开始前打印所有 engine path 和存在性。

------

- [ ] Step 2 — 运行验证

先做 batch 1-2 快速验证：

```bash
$ ./build/perfTest \
  --video /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 \
  --engineDir engines \
  --metadata models/best.metadata.json \
  --batchMin 1 \
  --batchMax 2 \
  --runs 1 \
  --maxFrames 100 \
  --warmupBatches 10 \
  --confThreshold 0.25 \
  --nmsIouThreshold 0.45 \
  --maxDetections 300 \
  --reportDir reports \
  --debug
# 预期：CSV 产生 2 行正式 run 数据，batchSize 分别为 1 和 2
```

再执行正式完整视频验证：

```bash
$ ./build/perfTest \
  --video /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 \
  --engineDir engines \
  --metadata models/best.metadata.json \
  --batchMin 1 \
  --batchMax 8 \
  --runs 3 \
  --maxFrames 0 \
  --warmupBatches 10 \
  --confThreshold 0.25 \
  --nmsIouThreshold 0.45 \
  --maxDetections 300 \
  --reportDir reports \
  --debug
# 预期：完整运行结束，CSV 产生 24 行正式 run 数据，Markdown 包含 batch 1-8 总览和结论

$ /home/Disk-6T/miniconda3/envs/AISentinel/bin/python - <<'PY'
import csv
with open('reports/metrics.csv', 'r', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
print(len(rows))
print(sorted({int(r['batchSize']) for r in rows}))
print(all(float(r['fps']) > 0 for r in rows))
print(all(int(r['frameCount']) > 0 for r in rows))
PY
# 预期：第一行输出 24
# 预期：第二行输出 [1, 2, 3, 4, 5, 6, 7, 8]
# 预期：第三行输出 True
# 预期：第四行输出 True
```

✅ **完成的标志：** batch 1-8 每个完整视频正式跑 3 次，CSV 有 24 行有效数据，Markdown 报告包含总览、明细、sanity check 和结论。

---

## 自我复审结果

### 规范覆盖

- 模型导出与 metadata：Task 2 覆盖。
- C++ 依赖、日志、debug 控制：Task 1 覆盖。
- metadata 和 manifest：Task 3、Task 5 覆盖。
- INT8 标定：Task 4 覆盖。
- TensorRT engine 构建：Task 5 覆盖。
- CUDA GPU 预处理：Task 6 覆盖。
- FFmpeg CUDA 解码：Task 7 覆盖。
- 线程队列：Task 8 覆盖。
- TensorRT runtime 推理：Task 9 覆盖。
- YOLOv8 后处理：Task 10 覆盖。
- NVML 采样：Task 11 覆盖。
- metrics 和报告：Task 12 覆盖。
- 完整流水线：Task 13 覆盖。
- batch 1-8 正式验证：Task 14 覆盖。

### 类型一致性

- `ModelMetadata`、`EngineManifest`、`EnvironmentInfo`、`RunMetrics`、`GpuMetricsSummary`、`GpuFrame`、`BatchResult`、`Detection` 在 Task 3/8/11/12 早期定义，并在后续任务沿用同名字段。
- `PerformanceTestResult`（Task 13）、`ReportContext`（Task 12）由 `runPerformanceTest` 返回并交给 `ReportWriter::writeMarkdown`，保证报告所需上下文（环境、视频、阈值、标定目录、sanity detections、manifest）闭环。
- `BoundedQueue` 构造签名 `(capacity, name, debug)` 在 Task 8 定义，Task 13 创建队列时传入对应 name 与 debug。
- `Detection.frameId` 与 `GpuFrame.frameId`、`BatchResult.frameIds` 统一为 `int64_t`。
- 队列 EOF 统一用 `BoundedQueue::close()`，`BatchResult` 不再带 `eof` 字段。
- `EngineManifest` 字段扩展后，Task 5 写出与 Task 3 结构一致，`perfTest` 加载时据此防误用旧 engine。
- `--debug` 从 Task 1 开始定义，后续所有详细日志均依赖该开关。
- `batchMin/batchMax/runs/maxFrames/warmupBatches` 在 Task 1 定义，后续命令沿用同名参数。

### 验证完整性

- 每个任务都有构建命令。
- 每个任务都有运行命令。
- 每个任务都有明确关键输出。
- 每个任务都有完成标志。
- 本计划未安排任何测试框架。
- 本计划未安排任何 Git 操作。
