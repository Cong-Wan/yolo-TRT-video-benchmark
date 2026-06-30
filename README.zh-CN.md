# YOLO TensorRT Performance Lab

[English README](README.md) | [完整性能报告](reports/performanceReport.md) | [原始指标 CSV](reports/metrics.csv)

这是一个面向 YOLOv8 TensorRT INT8 视频推理的 C++/CUDA 性能测试工具链，覆盖 NVDEC 硬件解码、CUDA GPU 预处理、TensorRT 推理、NVML 指标采样，以及 Markdown/CSV 性能报告生成。

## 项目概览

本项目用于在 NVIDIA GPU 上测试 YOLOv8 检测模型导出为 TensorRT INT8 engine 后的性能表现。它关注的是 **完整视频推理链路的端到端吞吐**，而不是只测 TensorRT 单独推理延迟。

完整链路包括：

1. YOLOv8 `.pt` 模型校验与 ONNX 导出。
2. TensorRT INT8 标定与固定 batch engine 构建。
3. FFmpeg CUDA/NVDEC 视频硬件解码。
4. CUDA GPU 预处理：NV12 转 NCHW RGB float32。
5. TensorRT 推理。
6. CPU YOLOv8 后处理。
7. NVML GPU 指标采样。
8. Markdown 与 CSV 性能报告生成。

当前测试目标是在 RTX 3090 上，对输入尺寸 `640x640`、输出 shape `[B, 7, 8400]` 的 YOLOv8 检测模型测试 batch 1 到 batch 8 的性能。

完整测试报告见 [`reports/performanceReport.md`](reports/performanceReport.md)。

## 为什么需要这个项目

很多 TensorRT benchmark 只测模型本身的推理耗时，但真实视频系统还包括很多额外环节：

- 视频 demux；
- 硬件解码；
- 像素格式转换；
- resize、letterbox、normalize；
- host/device 同步；
- D2H 输出拷贝；
- YOLO 后处理；
- 多线程队列等待；
- GPU 指标采样与报告写出。

如果只看 TensorRT 单独推理，很容易误判系统瓶颈。

当前 RTX 3090 测试结果就体现了这一点：batch 增大后，**纯 TensorRT 推理吞吐确实提高**，但 **单路视频端到端 FPS 下降**。原因是完整流水线瓶颈不在 TensorRT，而在帧供给、NVDEC 解码、host 侧处理和流水线同步节奏上。

## 当前模型信息

当前模型 metadata 存放在 [`models/best.metadata.json`](models/best.metadata.json)。

| 项目 | 值 |
|---|---|
| 任务类型 | detect |
| 输入名称 | `images` |
| 输入尺寸 | `640x640` |
| 输入布局 | `NCHW_RGB_FLOAT32_0_1` |
| 输出名称 | `output0` |
| 输出 shape | `[B, 7, 8400]` |
| 框格式 | `cxcywh` |
| 类别 | `fullBody`, `head`, `upperBody` |
| stride | `[8, 16, 32]` |
| ONNX 导出 | dynamic batch, opset 12, 禁用 NMS, simplify |

当前报告记录的模型 SHA256：

```text
bc686d5ef4528553f8ae8dd10b53e89cb56f6bdbddd02bd1c1b61325a93ad4c3
```

## 架构

```mermaid
flowchart LR
    pt[models/best.pt] --> export[scripts/exportOnnx.py]
    export --> onnx[models/best.onnx]
    export --> metadata[models/best.metadata.json]

    onnx --> modelTool[modelTool]
    metadata --> modelTool
    calib[INT8 calibration images] --> modelTool
    modelTool --> engines[batch1-batch8 INT8 engines]
    modelTool --> manifest[engineManifest.json]

    video[Test video] --> decode[Decode thread\nFFmpeg CUDA / NVDEC]
    decode --> q1[GpuFrame queue]
    q1 --> infer[Inference thread\nCUDA preprocess + TensorRT + D2H]
    engines --> infer
    metadata --> infer
    infer --> q2[BatchResult queue]
    q2 --> post[Postprocess thread\nYOLO decode + NMS]
    post --> report[Markdown / CSV reports]

    nvml[NVML sampling thread] --> report
```

`perfTest` 运行时线程：

| 线程 | 职责 |
|---|---|
| 解码线程 | 打开输入视频，通过 FFmpeg/NVDEC 解码 CUDA frame，并推入 `GpuFrame` 队列。 |
| 推理线程 | 收集 batch，执行 CUDA 预处理、TensorRT 推理、D2H 输出拷贝。 |
| 后处理线程 | 解析 YOLOv8 输出，还原原图坐标，执行 class-aware NMS。 |
| NVML 采样线程 | 采集 GPU utilization、显存、功耗、温度等指标。 |

队列使用有界阻塞队列，用于暴露流水线反压并避免内存无限增长。

## 仓库结构

```text
performanceAnalysis/
├── CMakeLists.txt
├── cmake/
│   └── findNvml.cmake
├── docs/
│   ├── recipe/
│   ├── flare/
│   └── codeReview/
├── include/
│   ├── appConfig.h
│   ├── boundedQueue.h
│   ├── cudaUtils.h
│   ├── engineBuilder.h
│   ├── frameTypes.h
│   ├── gpuMonitor.h
│   ├── gpuPreprocess.h
│   ├── inferRunner.h
│   ├── int8Calibrator.h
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
├── engines/
│   ├── batch1.int8.engine
│   ├── batch2.int8.engine
│   ├── ...
│   ├── batch8.int8.engine
│   ├── best.640x640.int8.calib.cache
│   └── engineManifest.json
├── reports/
│   ├── metrics.csv
│   └── performanceReport.md
├── scripts/
│   └── exportOnnx.py
└── src/
    ├── appConfig.cpp
    ├── cudaUtils.cpp
    ├── engineBuilder.cpp
    ├── gpuMonitor.cpp
    ├── gpuPreprocess.cu
    ├── inferRunner.cpp
    ├── int8Calibrator.cpp
    ├── jsonUtils.cpp
    ├── logger.cpp
    ├── metrics.cpp
    ├── modelToolMain.cpp
    ├── perfPipeline.cpp
    ├── perfTestMain.cpp
    ├── postProcessor.cpp
    ├── reportWriter.cpp
    └── videoDecoder.cpp
```

## 主要可执行程序

### `modelTool`

负责 TensorRT engine 构建。

能力包括：

- 校验依赖路径；
- 校验模型 metadata；
- 扫描 INT8 标定图片；
- 构建 batch 1-8 的 TensorRT INT8 engine；
- 写出 `engines/engineManifest.json`。

### `perfTest`

负责运行时性能测试。

能力包括：

- 校验依赖；
- 单独测试视频解码；
- 单独测试 TensorRT engine 加载与 dummy 推理；
- 后处理自检；
- 完整端到端 benchmark；
- 写出 [`reports/metrics.csv`](reports/metrics.csv)；
- 写出 [`reports/performanceReport.md`](reports/performanceReport.md)。

## 环境依赖

当前项目测试环境：

| 组件 | 版本 / 路径 |
|---|---|
| GPU | NVIDIA GeForce RTX 3090 |
| Driver | 580.142 |
| CUDA Runtime | 12.6 |
| TensorRT | 10.7.0 |
| FFmpeg | 7.1.1 |
| OpenCV | 4.14.0-pre |
| CMake | >= 3.24 |
| C++ | C++17 |
| CUDA C++ | CUDA C++17 |
| Python | 包含 Ultralytics、PyTorch、ONNX、ONNX Runtime 的环境 |

当前默认依赖路径：

| 依赖 | 默认路径 |
|---|---|
| TensorRT root | `/home/Disk-6T/tensorrt` |
| TensorRT libs | `/home/Disk-6T/tensorrt/targets/x86_64-linux-gnu/lib` |
| CUDA root | `/usr/local/cuda-12.6` |
| FFmpeg pkg-config | `/usr/local/ffmpeg7/lib/pkgconfig` |
| OpenCV_DIR | `/home/Disk-6T/opencv/build` |
| NVML header | `/usr/local/cuda-12.6/targets/x86_64-linux/include/nvml.h` |
| NVML library | `/usr/lib/x86_64-linux-gnu/libnvidia-ml.so` |

这些路径是本机绝对路径。换机器运行时，需要在 CMake 参数和运行配置中替换。

## 构建

配置：

```bash
PKG_CONFIG_PATH=/usr/local/ffmpeg7/lib/pkgconfig cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DTensorRT_ROOT=/home/Disk-6T/tensorrt \
  -DOpenCV_DIR=/home/Disk-6T/opencv/build \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.6
```

编译：

```bash
cmake --build build -j$(nproc)
```

预期产物：

```text
build/modelTool
build/perfTest
```

## 自检

benchmark 前建议先运行自检。

```bash
./build/modelTool --selfCheck --debug
```

```bash
./build/perfTest --selfCheck --debug
```

预期行为：

- 打印依赖路径；
- 检查 CUDA/TensorRT/FFmpeg/OpenCV/NVML；
- `perfTest` 执行队列与报告写出自检；
- 全部通过时返回码为 `0`。

## 导出 YOLOv8 ONNX 与 metadata

```bash
/home/Disk-6T/miniconda3/envs/AISentinel/bin/python scripts/exportOnnx.py \
  --model models/best.pt \
  --output models/best.onnx \
  --metadata models/best.metadata.json \
  --imgSize 640 \
  --debug
```

脚本会校验：

- YOLO task 为 `detect`；
- 输入尺寸为 `640`；
- 类别名与预期一致；
- stride 为 `[8, 16, 32]`；
- forward 输出 shape 为 `[1, 7, 8400]`；
- ONNX input 名称为 `images`；
- ONNX output 名称为 `output0`；
- ONNX graph 不包含 `NonMaxSuppression`；
- ONNX Runtime zero-input 输出无 NaN/Inf；
- 写入模型 SHA256。

## 构建 TensorRT INT8 Engines

构建 batch 1 到 batch 8 的 TensorRT INT8 engine：

```bash
./build/modelTool \
  --onnx models/best.onnx \
  --metadata models/best.metadata.json \
  --calibDir /home/Disk-6T/Datasets/person_head_upbody_int8_images \
  --engineDir engines \
  --batchMin 1 \
  --batchMax 8 \
  --debug
```

生成文件：

```text
engines/batch1.int8.engine
engines/batch2.int8.engine
engines/batch3.int8.engine
engines/batch4.int8.engine
engines/batch5.int8.engine
engines/batch6.int8.engine
engines/batch7.int8.engine
engines/batch8.int8.engine
engines/best.640x640.int8.calib.cache
engines/engineManifest.json
```

manifest 记录：

- 模型路径；
- ONNX 路径；
- metadata 路径；
- 模型 SHA256；
- TensorRT 版本；
- CUDA 版本；
- 标定 cache 路径；
- 每个 batch 的 engine 路径；
- 每个 batch 的输入/输出 shape。

`perfTest` 启动时会校验 manifest，避免误用旧 engine 或不匹配 engine。

## 运行完整 Benchmark

```bash
./build/perfTest \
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

输出文件：

```text
reports/metrics.csv
reports/performanceReport.md
```

`maxFrames=0` 表示处理完整视频。

完整 Markdown 报告见 [`reports/performanceReport.md`](reports/performanceReport.md)。

## 常用运行模式

### Decode-only

只测试视频解码吞吐，不跑 TensorRT 推理。

```bash
./build/perfTest \
  --video /path/to/video.mp4 \
  --decodeOnly \
  --maxFrames 10000
```

### Infer-only

只测试 TensorRT engine 加载和 dummy 推理。

```bash
./build/perfTest \
  --metadata models/best.metadata.json \
  --engineDir engines \
  --batchMin 1 \
  --batchMax 8 \
  --inferOnly \
  --warmupBatches 10 \
  --debug
```

### Postprocess-only

测试 YOLO 输出解析、坐标还原、class-aware NMS 和 clamp 逻辑。

```bash
./build/perfTest \
  --metadata models/best.metadata.json \
  --postOnly \
  --confThreshold 0.25 \
  --nmsIouThreshold 0.45 \
  --maxDetections 300 \
  --debug
```

## CLI 参数

### `modelTool`

```text
--onnx <path>        ONNX model path
--metadata <path>    metadata json path
--calibDir <path>    INT8 calibration image directory
--engineDir <path>   engine output directory
--batchMin <int>     minimum batch size, default 1
--batchMax <int>     maximum batch size, default 8
--selfCheck          run dependency self check
--debug              verbose logging
--help               show help
```

### `perfTest`

```text
--video <path>          input video path
--engineDir <path>      engine directory
--metadata <path>       metadata json path
--batchMin <int>        minimum batch size, default 1
--batchMax <int>        maximum batch size, default 8
--runs <int>            runs per batch, default 3
--maxFrames <int>       max frames, 0 for full video, default 0
--warmupBatches <int>   warmup batches, default 10
--confThreshold <f>     confidence threshold, default 0.25
--nmsIouThreshold <f>   NMS IoU threshold, default 0.45
--maxDetections <int>   max detections per frame, default 300
--reportDir <path>      report output directory, default reports
--decodeOnly            only decode video
--inferOnly             only run inference self-check
--postOnly              only run postprocessing self-check
--selfCheck             run dependency self check
--debug                 verbose logging
--help                  show help
```

## 当前 RTX 3090 测试结果摘要

环境：

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3090 |
| Driver | 580.142 |
| CUDA Runtime | 12.6 |
| TensorRT | 10.7.0 |
| FFmpeg | 7.1.1 |
| OpenCV | 4.14.0-pre |

完整报告见 [`reports/performanceReport.md`](reports/performanceReport.md)。

### 不同 batch 的端到端 FPS

```mermaid
xychart-beta
    title "End-to-end FPS by batch"
    x-axis "Batch size" [1, 2, 3, 4, 5, 6, 7, 8]
    y-axis "FPS" 780 --> 940
    bar [922.152, 886.169, 866.885, 823.610, 818.701, 817.400, 802.702, 811.190]
```

### 不同 batch 的纯 TensorRT 推理等效 FPS

```mermaid
xychart-beta
    title "Pure inference equivalent FPS by batch"
    x-axis "Batch size" [1, 2, 3, 4, 5, 6, 7, 8]
    y-axis "FPS" 1000 --> 3000
    line [1271.0, 1832.4, 2355.4, 2259.1, 2428.5, 2599.6, 2610.9, 2858.2]
```

完整视频 benchmark 指标表：

下表刻意区分 **完整 pipeline 吞吐** 和 **TensorRT-only GPU 推理时间**。

定义：

- `pipeline FPS`：完整视频流水线吞吐，由 `frameCount / endToEndMs` 计算。
- `pipeline ms/frame`：完整流水线的平均吞吐节拍，由 `avg endToEndMs / frameCount` 计算；这不是严格意义上的单帧驻留延迟。
- `TRT-only ms/batch`：TensorRT `context->enqueueV3` 周围的 CUDA event 时间，由 `inferenceMs / batchCount` 计算。
- `TRT-only ms/frame`：模型纯推理摊销到每帧的成本，由 `TRT-only ms/batch / batchSize` 计算。
- `TRT-only` 指标不包含解码、CUDA 预处理、D2H 拷贝、host 输出复制、CPU 后处理、NMS、队列等待或 CPU 调度开销。

| batch | pipeline FPS | pipeline ms/frame | TRT-only ms/batch | TRT-only ms/frame | GPU util |
|---:|---:|---:|---:|---:|---:|
| 1 | 922.152002 | 1.084438 | 0.786787 | 0.786787 | 75.220981% |
| 2 | 886.169404 | 1.128909 | 1.091445 | 0.545722 | 50.870633% |
| 3 | 866.884568 | 1.156656 | 1.273599 | 0.424533 | 40.446714% |
| 4 | 823.609845 | 1.214239 | 1.770464 | 0.442616 | 36.910716% |
| 5 | 818.701306 | 1.221452 | 2.058692 | 0.411738 | 34.314860% |
| 6 | 817.399979 | 1.223458 | 2.307812 | 0.384635 | 32.321960% |
| 7 | 802.701915 | 1.245809 | 2.680948 | 0.382993 | 31.798990% |
| 8 | 811.189671 | 1.232779 | 2.798508 | 0.349813 | 30.906347% |

关键解读：

- batch1 的 `TRT-only ms/frame < 1 ms`，是因为它只代表 INT8 TensorRT 在 GPU 上的 CUDA event 执行时间。
- batch1 的完整 pipeline 吞吐节拍约为 `1.084438 ms/frame`，不是 `0.786787 ms/frame`。
- batch8 的 `TRT-only ms/batch = 2.798508 ms`；因为一次 batch 包含 8 帧，所以摊销到每帧是 `2.798508 / 8 = 0.349813 ms/frame`。
- 摊销后的 `TRT-only ms/frame` 不是真实单帧端到端延迟。
- 纯 TensorRT 吞吐随 batch 增大整体提高；单路视频端到端 FPS 下降，是因为瓶颈不在 TensorRT 推理。

当前结论：

- 单路视频端到端 FPS 最优：**batch 1**。
- 纯 TensorRT 吞吐最优：**batch 8**。
- 完整流水线主要瓶颈：非 TensorRT 阶段，尤其是帧供给、NVDEC 解码、host 侧处理和流水线同步。

## NVDEC 解码上限实测

当前测试视频：

| 项目 | 值 |
|---|---|
| Codec | HEVC / H.265 Main |
| 分辨率 | 2560x1440 |
| 帧率 | 25 fps |
| Pixel format | yuvj420p |
| 解码路径 | FFmpeg CUDA / NVDEC |

### 并发解码总 FPS

```mermaid
xychart-beta
    title "NVDEC aggregate decode FPS"
    x-axis "Concurrent decode processes" [1, 2, 4, 8]
    y-axis "FPS" 750 --> 1100
    bar [827.7, 1046.8, 1057.0, 1059.2]
```

RTX 3090 在当前视频上的实测解码吞吐：

| 并发解码进程数 | 总帧数 | wall time | aggregate decode FPS |
|---:|---:|---:|---:|
| 1 | 10000 | 12.081s | 827.7 |
| 2 | 20000 | 19.105s | 1046.8 |
| 4 | 40000 | 37.843s | 1057.0 |
| 8 | 80000 | 75.526s | 1059.2 |

4 路并发复测结果：

| 指标 | 值 |
|---|---:|
| aggregate decode FPS | 1058.4 |
| average decoder utilization | 97.2% |
| max decoder utilization | 100.0% |

因此在当前 HEVC 2560x1440 输入下，RTX 3090 的 NVDEC 解码上限约为：

```text
1050-1060 FPS
```

按 25 FPS 每路换算，decode-only 理想条件下约等于 42 路 1440p25 HEVC 实时解码。真实端到端部署还需要为 demux、预处理、推理、后处理、显存带宽和调度预留余量。

## 报告文件

### [`reports/metrics.csv`](reports/metrics.csv)

每个 batch、每次 run 的机器可读指标。

关键字段：

| 字段 | 含义 |
|---|---|
| `batchSize` | TensorRT batch 大小。 |
| `runIndex` | 当前 batch 下的 run 序号。 |
| `frameCount` | 实际处理帧数。 |
| `batchCount` | 推理 batch 数。 |
| `endToEndMs` | 完整流水线耗时，不含 init/warmup。 |
| `fps` | `frameCount / endToEndMs`。 |
| `avgInferenceMsPerBatch` | TensorRT `context->enqueueV3` 周围的 CUDA event 时间；不包含解码、预处理、D2H、CPU 后处理、队列等待或调度。 |
| `decodeMs` | 解码线程生命周期，包含等待/反压。 |
| `postprocessMs` | 后处理线程生命周期，包含等待/反压。 |
| `avgGpuUtil` | NVML 平均 GPU utilization。 |
| `avgPowerW` | 平均功耗。 |
| `detectionCount` | 总检测数。 |
| `errorFrameCount` | 因输出异常被跳过的帧数。 |

### [`reports/performanceReport.md`](reports/performanceReport.md)

人类可读报告，包含：

- 测试环境；
- 模型信息；
- 测试方法；
- 总览表；
- 分 batch 详细结果；
- 检测结果 sanity check；
- FPS 口径解释；
- 瓶颈分析；
- NVDEC 解码上限实测；
- 最终结论。

## 计时口径说明

报告同时包含 end-to-end 计时和阶段计时，不能直接相加。

关键点：

- `endToEndMs` 是完整 pipeline FPS 的主要计时边界。
- `inferenceMs` 使用 CUDA event 统计 TensorRT enqueue 执行耗时。
- `preprocessMs` 和 `outputCopyMs` 也是 CUDA 阶段计时。
- `decodeMs` 和 `postprocessMs` 当前是线程生命周期，包含队列等待和反压。

所以 `decodeMs ≈ endToEndMs` 并不等价于 active decode 耗时占满全程，只能说明解码线程在整个 pipeline 期间基本都存活。

建议后续补充：

- `decodeActiveMs`；
- `decodeQueueWaitMs`；
- `postActiveMs`；
- `postQueueWaitMs`；
- `hostOutputAssignMs`；
- `queuePushWaitMs`；
- `queuePopWaitMs`；
- 队列占用随时间变化。

## GitHub 提交建议

公开 GitHub 仓库通常不建议提交大体积生成文件。

建议提交：

```text
CMakeLists.txt
cmake/
docs/
include/
scripts/
src/
reports/performanceReport.md
reports/metrics.csv
models/best.metadata.json
engines/engineManifest.json
README.md
README.zh-CN.md
```

通常不建议提交：

```text
build/
models/*.pt
models/*.onnx
engines/*.engine
engines/*.cache
*.log
.DS_Store
```

原因：

- `.pt`、`.onnx`、`.engine` 文件可能很大；
- TensorRT engine 与硬件、TensorRT 版本、CUDA 版本强相关；
- build 产物和日志是可再生成文件；
- 模型权重公开可能涉及模型/数据授权问题。

后续建议添加 `.gitignore` 固化这些规则。

## 已知限制

1. **本机路径较多**  
   当前依赖路径和数据路径多为本机绝对路径，换机器需要调整。

2. **偏向 RTX 3090 配置**  
   `CMAKE_CUDA_ARCHITECTURES` 默认是 `86`，对应 RTX 3090。其他 GPU 需要调整。

3. **模型假设固定**  
   代码校验的是一个 3 类 YOLOv8 检测模型，输出为 `[B,7,8400]`。

4. **后处理在 CPU 上执行**  
   YOLO 输出解析和 NMS 当前在 CPU 上完成。

5. **单推理线程**  
   benchmark 当前使用一个推理线程，未实现多路流或多 context 调度。

6. **TensorRT engine 不可移植**  
   `.engine` 文件与 TensorRT 版本、CUDA 版本、GPU 架构和驱动行为相关。

7. **阶段耗时需要谨慎解读**  
   部分阶段耗时包含队列等待，不能直接视为纯 active compute 时间。

## 故障排查

### CMake 找不到 FFmpeg

显式设置 `PKG_CONFIG_PATH`：

```bash
export PKG_CONFIG_PATH=/usr/local/ffmpeg7/lib/pkgconfig:$PKG_CONFIG_PATH
```

然后重新运行 CMake。

### 运行时找不到 TensorRT 库

检查 TensorRT lib 路径是否在 rpath 或 `LD_LIBRARY_PATH` 中：

```bash
export LD_LIBRARY_PATH=/home/Disk-6T/tensorrt/targets/x86_64-linux-gnu/lib:$LD_LIBRARY_PATH
```

### CUDA 版本不匹配

项目默认使用 CUDA 12.6：

```bash
/usr/local/cuda-12.6/bin/nvcc --version
```

如果你的默认 CUDA 不同，配置时传入：

```bash
-DCUDA_TOOLKIT_ROOT_DIR=/path/to/cuda
-DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc
```

### 视频解码格式校验失败

当前 decoder 预期：

- hardware format: `AV_PIX_FMT_CUDA`；
- software format: `NV12`；
- color range: full range；
- color space: BT.709。

如果输入视频颜色空间或范围不同，校验会按设计失败。

### batch 越大 FPS 越低

这在当前单路视频完整 pipeline 下是符合测试结果的。

需要区分：

- `avg fps` 是端到端 FPS；
- `TRT-only ms/frame` 是 TensorRT-only CUDA event 时间摊销到每帧的成本，不是端到端单帧延迟；
- 大 batch 下 GPU utilization 下降，说明 TensorRT 不是瓶颈。

## License

当前仓库尚未包含 license 文件。公开发布前建议补充 license。

常见选择：

- MIT：宽松开源协议；
- Apache-2.0：宽松开源协议，并包含明确专利授权；
- private/internal：如果模型或数据授权不明确，建议先保持内部使用。
