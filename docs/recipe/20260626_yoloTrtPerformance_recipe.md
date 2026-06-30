# YOLOv8 TensorRT INT8 Batch Performance Recipe

## 1. 背景与目标

当前项目为空项目，仅包含：

```plain
models/best.pt
```

目标是在 RTX 3090 上对同一个本地视频进行 YOLOv8 TensorRT INT8 batch 1-8 性能测试，并生成报告。测试链路强调：

- FFmpeg 7 + CUDA/NVDEC 硬解码。
- 解码帧到 GPU 预处理保持 GPU 侧，不做 CPU 回读；仅 TensorRT 输出为 CPU 后处理进行 D2H 拷贝。
- CUDA C++ 完成 GPU 预处理并写入 TensorRT input device buffer。
- TensorRT INT8 engine 执行 YOLOv8 推理。
- 使用独立后处理线程完成输出解析、阈值过滤、坐标还原和 NMS。
- 使用 NVML 在 C++ 程序内采集 GPU 指标。
- 输出 Markdown 与 CSV 报告。

## 2. 已确认路径、版本与探测结论

本节为 2026-06-27 在当前机器上实际探测得到的结论。后续实现以这些结论为准；若运行时检测结果与本节不一致，程序直接失败并输出明确错误，不静默猜测或降级。

### 2.1 已确认路径

| 项目 | 路径 | 结论 |
|---|---|---|
| TensorRT | `/home/Disk-6T/tensorrt` | 存在，软链到 `/home/Disk-6T/TensorRT-10.7.0.23` |
| TensorRT include | `/home/Disk-6T/tensorrt/include` | 存在 |
| TensorRT lib | `/home/Disk-6T/tensorrt/targets/x86_64-linux-gnu/lib` | 存在，包含 `libnvinfer.so` 与 `libnvonnxparser.so` |
| TensorRT trtexec | `/home/Disk-6T/tensorrt/targets/x86_64-linux-gnu/bin/trtexec` | 存在 |
| OpenCV | `/home/Disk-6T/opencv` | 存在 |
| OpenCV CMake | `/home/Disk-6T/opencv/build/OpenCVConfig.cmake` | 存在 |
| libtorch | `/home/Disk-6T/libtorch` | 存在，但第一版不作为强制依赖 |
| FFmpeg 7 | `/usr/local/ffmpeg7` | 存在 |
| FFmpeg pkg-config | `/usr/local/ffmpeg7/lib/pkgconfig` | 存在，包含 `libavformat`、`libavcodec`、`libavutil` |
| CUDA | `/usr/local/cuda-12.6` | 存在，`nvcc` 为 12.6.20 |
| NVML header | `/usr/local/cuda-12.6/targets/x86_64-linux/include/nvml.h` | 存在 |
| NVML lib | `/usr/lib/x86_64-linux-gnu/libnvidia-ml.so` | 存在 |
| Python | `/home/Disk-6T/miniconda3/envs/AISentinel/bin/python` | 存在 |
| YOLOv8 pt 模型 | `models/best.pt` | 存在 |
| 测试视频 | `/home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4` | 存在 |
| INT8 标定图片 | `/home/Disk-6T/Datasets/person_head_upbody_int8_images` | 存在 |

`libtorch` 第一版不作为强制依赖。主性能链路使用 TensorRT，Python 只负责读取 `.pt` 元信息和导出 ONNX，引入 libtorch 会增加链接复杂度但不提升当前测试价值。

### 2.2 已确认版本

| 项目 | 已确认版本 |
|---|---|
| GPU | NVIDIA GeForce RTX 3090，24576 MiB |
| NVIDIA Driver | 580.142 |
| nvidia-smi 显示 CUDA | 13.0 |
| 编译用 CUDA | 12.6.20 |
| TensorRT | 10.7.0.23 |
| FFmpeg | 7.1.1 |
| OpenCV C++ 构建 | 4.14.0 |
| Python | 3.10.0 |
| ultralytics | 8.3.109 |
| torch | 2.7.0+cu126 |
| onnx | 1.20.1 |
| onnxruntime | 1.23.2 |
| Python cv2 | 4.10.0 |
| Python tensorrt | 10.7.0 |

### 2.3 已确认模型事实

| 项目 | 结论 |
|---|---|
| 模型路径 | `models/best.pt` |
| 模型大小 | 22,540,259 bytes |
| 模型 SHA256 | `bc686d5ef4528553f8ae8dd10b53e89cb56f6bdbddd02bd1c1b61325a93ad4c3` |
| Ultralytics 任务 | `detect` |
| 模型结构 | YOLOv8s detection model |
| 输入尺寸 | `640x640`，来自 `.pt` 的 `overrides/train_args imgsz=640` |
| 输入通道 | RGB，NCHW，float32，归一化到 `[0, 1]` |
| stride | `[8, 16, 32]` |
| 类别数 | 3 |
| 类别名 | `{0: "fullBody", 1: "head", 2: "upperBody"}` |
| PyTorch forward 输出 | `(1, 7, 8400)` |
| 临时 ONNX 导出 | 成功，opset 12，`dynamic=True`，`nms=False`，`simplify=True` |
| ONNX input | `images`，`FLOAT`，`['batch', 3, 'height', 'width']` |
| ONNX output | `output0`，`FLOAT`，`['batch', 7, anchors]`，640 输入时 anchors 为 8400 |
| ONNX NMS | 不包含 `NonMaxSuppression` 节点 |
| TensorRT 解析 smoke test | TensorRT 10.7 成功解析临时 ONNX，并成功构建 batch1 FP16 probe engine |

已确认的 YOLOv8 输出语义：

```plain
output0 shape = [batch, 7, 8400]
7 = 4 box values + 3 class scores
box layout = [centerX, centerY, width, height]
class score layout = [fullBodyScore, headScore, upperBodyScore]
坐标单位 = 640x640 letterbox 输入尺度上的像素坐标
NMS = 不在 TensorRT engine 内，由 C++ 后处理完成
```

后处理不得假设 80 类或 objectness 通道。本模型没有单独 objectness 输出，候选框置信度使用 `max(classScores)`。

### 2.4 已确认视频与标定数据事实

| 项目 | 结论 |
|---|---|
| 视频 codec | HEVC Main |
| 视频分辨率 | `2560x1440` |
| 视频帧率 | `25 fps` |
| 视频时长 | `1799.38 s` |
| 视频原始 pix_fmt | `yuvj420p` |
| 色彩范围 | full range / `pc` |
| 色彩空间 | BT.709 |
| CUDA 解码 frame format | `AV_PIX_FMT_CUDA` |
| CUDA hw frame sw_format | `nv12` |
| CUDA frame 尺寸 | `2560x1440` |
| CUDA frame linesize | plane0 = 2560，plane1 = 2560 |
| 标定图片数量 | 500 |
| 标定图片可读数量 | 500 |
| 标定图片格式 | 全部 `.png` |
| 标定图片通道 | OpenCV `IMREAD_COLOR` 后全部为 3 通道 BGR |
| 标定图片尺寸 | 395 张 `1920x1080`，105 张 `3840x2160` |

第一版只支持当前已确认的视频解码形态：`AV_PIX_FMT_CUDA + sw_format=NV12 + full-range BT.709`。如果后续输入视频解码为 P010、YUV420P software frame、limited range 或非 BT.709，程序直接失败并提示当前第一版不支持该格式。

## 3. 总体架构

```mermaid
flowchart TD
    A[models/best.pt] --> B[Python/Ultralytics 导出 ONNX + metadata]
    B --> C[C++ TensorRT Builder]
    D[INT8 标定图片目录] --> C
    C --> E[batch1-batch8 INT8 engines + manifest]

    F[本地视频] --> G[FFmpeg/NVDEC 解码线程]
    G --> H[GPU Frame Queue]
    H --> I[TensorRT 推理线程]
    I --> J[Batch Result Queue]
    J --> K[CPU 后处理线程]
    L[NVML 采样线程] --> M[指标聚合器]
    K --> M
    M --> N[Markdown + CSV 报告]
```

第一版范围包含三类能力：

1. 模型准备：`.pt -> ONNX + metadata -> batch1-batch8 INT8 engine`。
2. 性能测试：解码、GPU 预处理、推理、后处理、GPU 采样。
3. 报告生成：`performanceReport.md` 与 `metrics.csv`。

第一版不做：可视化 UI、多视频批量测试、多 GPU 调度、多推理线程、复杂多 CUDA stream 流水线、业务系统接入、完整视频预热、非 NV12 视频格式兼容。

## 4. 模型导出与 Engine 构建

### 4.1 Python 导出 ONNX

使用指定 Python 环境完成两件事：

1. 读取 `models/best.pt` 的 YOLO/Ultralytics 元信息，并验证输入尺寸为 `640x640`、类别数为 3、类别名为 `fullBody/head/upperBody`。
2. 导出 ONNX，要求：
   - `imgsz=640`。
   - `opset=12`。
   - `dynamic=true`。
   - `simplify=true`。
   - `nms=false`。
   - 保留 YOLOv8 图内 decode、DFL、sigmoid 等计算。

导出 ONNX 后必须读取 ONNX graph 并确认：

```plain
input name  = images
input shape = [batch, 3, height, width]
output name = output0
output rank = 3
output shape at 640x640 = [batch, 7, 8400]
NonMaxSuppression node = absent
```

虽然 ONNX 的 batch/height/width 是动态维度，第一版 TensorRT engine 只构建并运行固定输入 shape：`[batchN, 3, 640, 640]`。不支持运行时切换模型输入尺寸。

导出脚本同时写出：

```plain
models/best.onnx
models/best.metadata.json
```

`models/best.metadata.json` 必须至少包含：

```json
{
  "modelPath": "models/best.pt",
  "onnxPath": "models/best.onnx",
  "modelSha256": "bc686d5ef4528553f8ae8dd10b53e89cb56f6bdbddd02bd1c1b61325a93ad4c3",
  "task": "detect",
  "inputWidth": 640,
  "inputHeight": 640,
  "inputName": "images",
  "inputLayout": "NCHW_RGB_FLOAT32_0_1",
  "outputName": "output0",
  "outputShapeFor640": [1, 7, 8400],
  "boxLayout": "cxcywh",
  "classCount": 3,
  "classNames": ["fullBody", "head", "upperBody"],
  "stride": [8, 16, 32],
  "exportArgs": {
    "imgsz": 640,
    "opset": 12,
    "dynamic": true,
    "simplify": true,
    "nms": false
  }
}
```

如果 `.pt` 元信息、ONNX graph 或导出后的 metadata 与上述已确认事实不一致，导出流程直接失败。脚本可以提供 `--imgSize 640` 参数，但不得静默默认 640；当模型元信息缺失时，必须由用户显式传入。

### 4.2 C++ TensorRT Builder

C++ 工具读取 ONNX 与 metadata，并生成 8 个固定 batch 的 INT8 engine：

```plain
engines/batch1.int8.engine
engines/batch2.int8.engine
engines/batch3.int8.engine
engines/batch4.int8.engine
engines/batch5.int8.engine
engines/batch6.int8.engine
engines/batch7.int8.engine
engines/batch8.int8.engine
```

每个 engine 使用一个固定 optimization profile：

```plain
min = opt = max = [batchN, 3, 640, 640]
```

这样 batch 1-8 的性能对比更公平，也避免运行时 shape 切换影响计时。

构建完成后同时生成：

```plain
engines/engineManifest.json
```

manifest 必须记录：模型路径、模型 SHA256、ONNX 路径、ONNX input/output 信息、输入尺寸、batch 列表、engine 文件列表、TensorRT 版本、CUDA 版本、INT8 calibration cache 路径、构建时间。`perfTest` 加载 engine 前必须读取 manifest 并校验模型与输入尺寸，避免误用旧 engine。

TensorRT C++ 实现以 TensorRT 10.7 API 为准，运行时必须使用 name-based tensor API：

```plain
ICudaEngine::getIOTensorName
IExecutionContext::setInputShape
IExecutionContext::setTensorAddress
IExecutionContext::enqueueV3
IExecutionContext::getTensorShape
```

加载 engine 后必须：

1. 查询 input tensor 名称、dtype、shape。
2. 设置当前 batch 对应 input shape。
3. 查询 output tensor shape。
4. 验证 output 为 `[batchN, 7, 8400]`。
5. 按实际 output shape 分配 device output buffer 与 pinned host output buffer。
6. 若任何 shape、dtype 或 tensor 名称与 metadata 不一致，直接失败。

### 4.3 INT8 Calibrator

- C++ 实现自定义 TensorRT INT8 Calibrator。
- 标定图片目录为 `/home/Disk-6T/Datasets/person_head_upbody_int8_images`。
- 当前已确认标定集有 500 张可读 PNG，尺寸为 `1920x1080` 和 `3840x2160`。
- OpenCV 负责读取标定图片，读取后为 BGR，需要显式转换为 RGB。
- 标定预处理必须与正式推理的模型输入语义一致：
  - RGB 通道顺序。
  - letterbox 到 `640x640`。
  - padding value = 114。
  - normalize = `value / 255.0`。
  - layout = NCHW。
  - dtype = float32。
- 标定 CPU resize 插值使用 bilinear；正式 GPU 预处理也使用 bilinear。
- 生成 calibration cache，避免重复标定。
- 标定和 engine 构建耗时不计入性能测试主报告。

建议 calibration cache 路径：

```plain
engines/best.640x640.int8.calib.cache
```

### 4.4 INT8 定义

Builder 启用 INT8 模式。对于 TensorRT 不支持 INT8 的个别层，允许 TensorRT 自动回退到 FP16/FP32。报告中明确说明 engine 是 TensorRT calibrated INT8 engine，实际逐层精度由 TensorRT 优化器决定。

第一版不要求逐层强制 INT8；不使用 `precisionConstraints=obey` 一类会导致构建失败概率上升的强约束。

## 5. 运行时线程与数据流

运行时每次正式 run 使用：

```plain
1 个解码线程
1 个推理线程
1 个后处理线程
1 个 NVML 采样线程
```

### 5.1 解码线程

- 每次正式 run 重新打开同一个视频。
- 使用 FFmpeg 7 C API + CUDA/NVDEC。
- 必须创建 CUDA hw device context。
- 必须要求输出 `AV_PIX_FMT_CUDA`。
- 已确认当前视频 CUDA frame 的 `AVHWFramesContext::sw_format` 为 `AV_PIX_FMT_NV12`。
- 已确认当前视频为 HEVC Main，`2560x1440`，25 fps，full range，BT.709。
- 第一版只支持 `AV_PIX_FMT_CUDA + NV12 + full-range BT.709`。不满足时直接失败。
- 解码帧包装为 `gpuFrame`，至少包含：frame id、原始宽高、GPU plane pointer、pitch/stride、pixel format、sw format、color range、color space、FFmpeg `AVFrame` 引用。
- 放入有界 `gpuFrameQueue`。
- 队列满时阻塞，避免显存无限增长。
- 解码结束后发送 EOF 标记。

### 5.2 GPU 预处理

CUDA C++ kernel 完成 GPU 预处理并直接写入 TensorRT input device buffer：

```plain
NVDEC CUDA NV12 frame
→ full-range BT.709 NV12 to RGB
→ letterbox resize to 640x640
→ padding value 114
→ normalize value / 255.0
→ NCHW RGB float32
→ TensorRT input device buffer
```

letterbox 规则固定为：

```plain
inputWidth = 640
inputHeight = 640
scale = min(inputWidth / originalWidth, inputHeight / originalHeight)
resizedWidth = round(originalWidth * scale)
resizedHeight = round(originalHeight * scale)
padX = (inputWidth - resizedWidth) / 2
padY = (inputHeight - resizedHeight) / 2
```

对于当前视频 `2560x1440`，letterbox 参数为：

```plain
scale = 0.25
resizedWidth = 640
resizedHeight = 360
padX = 0
padY = 140
```

后处理坐标还原必须使用 batchResult 中保存的 `scale/padX/padY/originalWidth/originalHeight`，不要重新推导。

### 5.3 推理线程

- 从 `gpuFrameQueue` 取连续帧。
- 按当前 batch size 聚合 batch。
- 尾帧不足 batch 时复制最后一帧补齐，但统计只计真实帧。
- 补齐帧仅用于满足固定 batch engine 输入 shape，不进入后处理、不计入 `frameCount`。
- 执行 TensorRT INT8 inference。
- TensorRT 输出异步 D2H copy 到 pinned host output buffer。
- 生成 `batchResult` 放入有界 `batchResultQueue`。
- `batchResult` 至少包含：batch id、frame id 列表、原始宽高、letterbox 参数、host output buffer、真实帧数量、preprocess/inference/outputCopy 计时。

### 5.4 后处理线程

- 从 `batchResultQueue` 取结果。
- 对真实帧逐帧执行：
  - 解析 `output0 [batch, 7, 8400]`。
  - 对每个 anchor 读取 `[cx, cy, w, h]`。
  - 在 3 个类别分数中取最大值作为 confidence。
  - `confidence >= confThreshold` 的候选框进入 NMS。
  - 将 `cxcywh` 转为 `xyxy`。
  - 使用 `scale/padX/padY` 从 `640x640` letterbox 输入坐标还原到原视频坐标。
  - 坐标 clamp 到 `[0, originalWidth/Height]`。
  - 执行 class-aware NMS。
- 记录 batch 与 frame 级后处理耗时。
- 汇总检测数量、真实处理帧数、异常帧数等信息。
- 收到 EOF result 后退出。

### 5.5 后处理边界

TensorRT engine 内包含 YOLOv8 decode、DFL、sigmoid 等 ONNX 图内计算，不包含 NMS。

C++ 后处理包含输出解析、置信度过滤、坐标还原和 NMS。

### 5.6 后处理参数

为避免性能结果不可复现，第一版固定默认后处理参数，并允许命令行覆盖：

- `confThreshold=0.25`
- `nmsIouThreshold=0.45`
- `maxDetections=300`

正式报告必须记录实际使用的后处理参数。

## 6. 测试协议

对 batch size 1-8 分别测试：

```plain
batch1.int8.engine: 完整视频正式跑 3 次
batch2.int8.engine: 完整视频正式跑 3 次
batch3.int8.engine: 完整视频正式跑 3 次
batch4.int8.engine: 完整视频正式跑 3 次
batch5.int8.engine: 完整视频正式跑 3 次
batch6.int8.engine: 完整视频正式跑 3 次
batch7.int8.engine: 完整视频正式跑 3 次
batch8.int8.engine: 完整视频正式跑 3 次
```

每个 batch size 的流程：

1. 加载对应 engine。
2. 创建 TensorRT context 与 CUDA buffer。
3. 设置 input shape 为 `[batchN, 3, 640, 640]` 并校验 output shape 为 `[batchN, 7, 8400]`。
4. 做模型级 TensorRT warm-up：使用当前 batch size 的 zero-filled device input 连续 enqueue 10 次，不包含解码、后处理和 NVML 采样。
5. 正式完整视频测试 3 次。
6. 汇总 avg/min/max。

模型初始化、engine 加载、context 创建、buffer 分配与 warm-up 单独记录，不计入端到端主性能。

第一版 run 级别只有 3 次样本，不统计 run 级 p95，避免给出统计意义不足的指标。若后续要统计 p95，应新增 batch/frame 级 latency 明细字段后再计算。

短跑验证使用 `--maxFrames 100`。正式测试使用 `--maxFrames 0` 或不传，表示完整视频。

## 7. 计时指标

每次正式 run 记录：

| 指标 | 含义 |
|---|---|
| `frameCount` | 真实处理帧数，不包含尾 batch 补齐帧 |
| `batchCount` | 实际推理 batch 数，包含尾部补齐 batch |
| `decodeMs` | NVDEC 解码累计耗时 |
| `preprocessMs` | CUDA 预处理累计耗时 |
| `inferenceMs` | TensorRT enqueue 到完成的 GPU 耗时 |
| `outputCopyMs` | device 到 host 输出拷贝耗时 |
| `postprocessMs` | 输出解析、阈值过滤、坐标还原、NMS 耗时 |
| `endToEndMs` | 从开始读取视频到最后真实帧完成后处理 |
| `fps` | `frameCount / endToEndSeconds` |
| `avgLatencyMsPerFrame` | `endToEndMs / frameCount` |
| `avgInferenceMsPerBatch` | `inferenceMs / batchCount` |
| `initMs` | engine/context/buffer 初始化耗时，单独记录 |
| `warmupMs` | 模型级 warm-up 耗时，单独记录 |

注意：由于解码、推理、后处理是并行流水线，各阶段累计耗时不是 `endToEndMs` 的可相加分解。阶段耗时用于瓶颈定位，`endToEndMs` 与 `fps` 用于整体吞吐判断。

## 8. GPU 指标

C++ 程序内集成 NVML 采样线程。当前机器已确认：

```plain
nvml.h = /usr/local/cuda-12.6/targets/x86_64-linux/include/nvml.h
libnvidia-ml.so = /usr/lib/x86_64-linux-gnu/libnvidia-ml.so
```

CMake 找不到 `nvml.h` 或 `libnvidia-ml.so` 时直接配置失败，不静默跳过。

正式 run 期间采样，采样间隔为 200ms。采样边界为：

```plain
runStart 前启动采样线程
runStart 到 runEnd 之间的样本计入统计
runEnd 后停止采样线程
样本数为 0 时该 run 失败
```

记录：

| 指标 | 统计 |
|---|---|
| GPU utilization | avg / max |
| Memory utilization | avg / max |
| GPU memory used | avg / max |
| Power draw | avg / max |
| Temperature | avg / max |

短跑验证阶段的 GPU 指标只用于确认采样链路可用，不作为正式性能结论。

## 9. 报告输出

输出目录：

```plain
reports/
```

输出文件：

```plain
reports/performanceReport.md
reports/metrics.csv
```

### 9.1 Markdown 报告结构

```plain
# RTX 3090 YOLOv8 TensorRT INT8 Batch Performance Report

## 测试环境
## 模型与数据
## 测试方法
## 总览表
## 分 batch 详细结果
## 检测结果 sanity check
## 结论
```

报告需要包含：GPU、Driver/CUDA/TensorRT/FFmpeg/OpenCV 版本、视频路径、模型路径、模型 SHA256、标定数据路径、输入尺寸、类别名、ONNX input/output 信息、engine 列表、后处理阈值、计时边界、batch 1-8 总览和每次 run 明细。

### 9.2 CSV 字段

`metrics.csv` 一行代表一个 batch size 的一次正式 run：

```plain
batchSize,runIndex,frameCount,batchCount,
initMs,warmupMs,endToEndMs,fps,avgLatencyMsPerFrame,avgInferenceMsPerBatch,
decodeMs,preprocessMs,inferenceMs,outputCopyMs,postprocessMs,
avgGpuUtil,maxGpuUtil,avgMemUtil,maxMemUtil,
avgMemUsedMb,maxMemUsedMb,avgPowerW,maxPowerW,avgTempC,maxTempC,
detectionCount,errorFrameCount
```

## 10. 工程结构

建议结构：

```plain
performanceAnalysis/
├── CMakeLists.txt
├── models/
│   ├── best.pt
│   ├── best.onnx
│   └── best.metadata.json
├── scripts/
│   └── exportOnnx.py
├── src/
│   ├── main.cpp
│   ├── engineBuilder.cpp
│   ├── int8Calibrator.cpp
│   ├── videoDecoder.cpp
│   ├── frameQueue.cpp
│   ├── inferRunner.cpp
│   ├── postProcessor.cpp
│   ├── gpuPreprocess.cu
│   ├── gpuMonitor.cpp
│   ├── metrics.cpp
│   └── reportWriter.cpp
├── include/
│   ├── appConfig.h
│   ├── engineBuilder.h
│   ├── int8Calibrator.h
│   ├── videoDecoder.h
│   ├── frameQueue.h
│   ├── inferRunner.h
│   ├── postProcessor.h
│   ├── gpuPreprocess.h
│   ├── gpuMonitor.h
│   ├── metrics.h
│   └── reportWriter.h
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
└── build/
```

代码文件使用小驼峰命名。新建代码文件添加文件头，初始版本号为 1.0。

建议可执行目标：

```plain
modelTool
perfTest
```

`exportOnnx.py` 负责 `.pt -> ONNX + metadata`。

`modelTool` 负责读取 ONNX/metadata、执行 INT8 标定、生成 batch1-batch8 engine 与 manifest。

`perfTest` 负责加载 engine、执行完整视频性能测试、采集指标并生成报告。

CMake 依赖查找以已确认路径为准：

```plain
TensorRT_ROOT=/home/Disk-6T/tensorrt
OpenCV_DIR=/home/Disk-6T/opencv/build
FFmpeg PKG_CONFIG_PATH=/usr/local/ffmpeg7/lib/pkgconfig
CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.6
NVML include=/usr/local/cuda-12.6/targets/x86_64-linux/include
NVML lib=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so
```

## 11. 运行方式

```bash
/home/Disk-6T/miniconda3/envs/AISentinel/bin/python scripts/exportOnnx.py \
  --model models/best.pt \
  --output models/best.onnx \
  --metadata models/best.metadata.json \
  --imgSize 640

./modelTool \
  --onnx models/best.onnx \
  --metadata models/best.metadata.json \
  --calibDir /home/Disk-6T/Datasets/person_head_upbody_int8_images \
  --engineDir engines

./perfTest \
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
  --reportDir reports
```

短跑验证命令：

```bash
./perfTest \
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
  --reportDir reports
```

## 12. 错误处理

以下情况直接失败并输出明确错误，不静默降级：

- 依赖路径不存在。
- FFmpeg 不支持 CUDA hwaccel。
- 解码输出不是 `AV_PIX_FMT_CUDA`。
- CUDA hw frame sw_format 不是 `NV12`。
- 视频 color range 不是 full range。
- 视频 color space 不是 BT.709。
- NVML 初始化失败。
- `nvml.h` 或 `libnvidia-ml.so` 找不到。
- TensorRT engine 加载失败。
- batch engine 缺失。
- `engineManifest.json` 缺失或与 metadata 不一致。
- ONNX 无法解析。
- ONNX 输入尺寸不明确。
- ONNX input/output 名称或 shape 与 metadata 不一致。
- TensorRT runtime output shape 不是 `[batchN, 7, 8400]`。
- 标定图片目录为空或图片不可读。
- INT8 标定或 engine 构建失败。
- 队列异常终止。
- 报告文件无法写入。
- 后处理阈值参数非法。
- `frameCount`、`batchCount` 或 NVML 样本数为 0。

## 13. 验证计划

1. 环境验证：确认所有已记录依赖路径存在，版本信息能读取。
2. 构建验证：CMake 配置成功，`modelTool` 与 `perfTest` 编译成功。
3. 模型验证：ONNX 导出成功，metadata 写出成功，ONNX input/output 与本 recipe 一致。
4. TensorRT 解析验证：TensorRT 能加载 ONNX，并能为 batch1-batch8 构建 INT8 engine。
5. Engine 加载验证：`perfTest` 能加载每个 engine，设置 input shape 后 output shape 为 `[batchN, 7, 8400]`。
6. 解码验证：能打开指定视频，能用 NVDEC 输出 `AV_PIX_FMT_CUDA` frame，sw_format 为 NV12，尺寸为 `2560x1440`。
7. 预处理验证：当前视频首帧 letterbox 参数为 `scale=0.25,padX=0,padY=140`。
8. 后处理 sanity check：对前几帧记录检测摘要，至少包含 `frameId,classId,confidence,x1,y1,x2,y2`，确认无 NaN、无 Inf、坐标未整体越界。
9. 短跑验证：先跑 100 帧，验证三线程流水线能正常退出，报告能生成。
10. 正式验证：batch1-batch8 每个完整视频跑 3 次，报告包含阶段指标和 GPU 指标。

## 14. 成功标准

- 成功导出 `models/best.onnx` 与 `models/best.metadata.json`。
- metadata 准确记录输入尺寸 640、类别数 3、类别名和 `output0 [B,7,8400]`。
- 成功构建 batch1-batch8 的 TensorRT INT8 engine 与 `engineManifest.json`。
- `perfTest` 能对同一个视频完成 batch1-batch8 的 3 次完整正式测试。
- 报告包含端到端性能、分阶段耗时、GPU 指标、检测 sanity check 和 batch 对比结论。
- 程序在依赖缺失、解码格式不匹配、engine 缺失、metadata 不一致等情况下给出明确错误。
