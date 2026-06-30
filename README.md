# YOLO TensorRT Performance Lab

[中文文档](README.zh-CN.md) | [Full benchmark report](reports/performanceReport.md) | [Raw metrics CSV](reports/metrics.csv)

C++/CUDA benchmark toolkit for YOLOv8 TensorRT INT8 video inference with NVDEC, GPU preprocessing, NVML metrics, and batch performance reports.

## Overview

This project benchmarks a YOLOv8 detection model exported to TensorRT INT8 engines on NVIDIA GPUs. It focuses on **end-to-end video inference throughput**, not only raw TensorRT inference latency.

The pipeline covers:

1. YOLOv8 `.pt` model validation and ONNX export.
2. TensorRT INT8 calibration and fixed-batch engine generation.
3. FFmpeg CUDA/NVDEC video decoding.
4. CUDA GPU preprocessing from NV12 to NCHW RGB float32.
5. TensorRT inference.
6. CPU YOLOv8 postprocessing.
7. NVML GPU metric sampling.
8. Markdown and CSV performance report generation.

The current benchmark target is an RTX 3090 running batch sizes 1 through 8 for a YOLOv8 detection model with input size `640x640` and output shape `[B, 7, 8400]`.

For full benchmark details, see [`reports/performanceReport.md`](reports/performanceReport.md).

## Why This Project Exists

Raw TensorRT benchmark numbers are often misleading for real video systems. A production-like video inference path also includes:

- video demux and hardware decode,
- pixel format conversion,
- resize and letterbox preprocessing,
- host/device synchronization,
- D2H output copy,
- YOLO postprocessing,
- queueing between pipeline stages,
- GPU monitoring and reporting.

This repository measures the full path so batch-size behavior can be understood in context.

For example, in the current RTX 3090 result, larger batch sizes improve **pure TensorRT inference throughput**, but reduce **single-stream end-to-end FPS** because the bottleneck shifts to non-inference stages such as frame supply, NVDEC decode, host-side processing, and pipeline synchronization.

## Current Model Facts

The current model metadata is stored in [`models/best.metadata.json`](models/best.metadata.json).

| Item | Value |
|---|---|
| Task | detect |
| Input name | `images` |
| Input size | `640x640` |
| Input layout | `NCHW_RGB_FLOAT32_0_1` |
| Output name | `output0` |
| Output shape | `[B, 7, 8400]` |
| Box layout | `cxcywh` |
| Classes | `fullBody`, `head`, `upperBody` |
| Stride | `[8, 16, 32]` |
| ONNX export | dynamic batch, opset 12, NMS disabled, simplified |

The model SHA256 currently recorded in the report is:

```text
bc686d5ef4528553f8ae8dd10b53e89cb56f6bdbddd02bd1c1b61325a93ad4c3
```

## Architecture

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

Runtime threads used by `perfTest`:

| Thread | Responsibility |
|---|---|
| Decode thread | Opens the input video, decodes CUDA frames through FFmpeg/NVDEC, pushes `GpuFrame` objects. |
| Inference thread | Batches frames, runs CUDA preprocessing, TensorRT inference, D2H output copy. |
| Postprocess thread | Parses YOLOv8 output, restores boxes to original coordinates, runs class-aware NMS. |
| NVML thread | Samples GPU utilization, memory usage, power, and temperature. |

Queues are bounded to expose pipeline backpressure and avoid unbounded memory growth.

## Repository Layout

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

## Main Executables

### `modelTool`

Responsible for TensorRT engine generation.

It can:

- validate dependency paths,
- validate model metadata,
- scan INT8 calibration images,
- build batch-specific TensorRT INT8 engines,
- write `engines/engineManifest.json`.

### `perfTest`

Responsible for runtime benchmarking.

It can:

- validate dependencies,
- decode video only,
- load TensorRT engines only,
- run postprocessing self-check,
- run full end-to-end benchmark,
- write [`reports/metrics.csv`](reports/metrics.csv),
- write [`reports/performanceReport.md`](reports/performanceReport.md).

## Requirements

The current project was tested with:

| Component | Version / Path |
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
| Python | Python environment with Ultralytics, PyTorch, ONNX, ONNX Runtime |

Default local dependency paths used by the project:

| Dependency | Default path |
|---|---|
| TensorRT root | `/home/Disk-6T/tensorrt` |
| TensorRT libs | `/home/Disk-6T/tensorrt/targets/x86_64-linux-gnu/lib` |
| CUDA root | `/usr/local/cuda-12.6` |
| FFmpeg pkg-config | `/usr/local/ffmpeg7/lib/pkgconfig` |
| OpenCV_DIR | `/home/Disk-6T/opencv/build` |
| NVML header | `/usr/local/cuda-12.6/targets/x86_64-linux/include/nvml.h` |
| NVML library | `/usr/lib/x86_64-linux-gnu/libnvidia-ml.so` |

These paths are machine-specific. If you run this project on another machine, pass replacement paths to CMake and update runtime paths where needed.

## Build

Configure:

```bash
PKG_CONFIG_PATH=/usr/local/ffmpeg7/lib/pkgconfig cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DTensorRT_ROOT=/home/Disk-6T/tensorrt \
  -DOpenCV_DIR=/home/Disk-6T/opencv/build \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.6
```

Build:

```bash
cmake --build build -j$(nproc)
```

Expected outputs:

```text
build/modelTool
build/perfTest
```

## Self Checks

Run dependency and component self-checks before benchmarking.

```bash
./build/modelTool --selfCheck --debug
```

```bash
./build/perfTest --selfCheck --debug
```

Expected behavior:

- dependency paths are printed,
- CUDA/TensorRT/FFmpeg/OpenCV/NVML availability is checked,
- queue and report writer self-checks run in `perfTest`,
- command exits with code `0` if everything is valid.

## Export YOLOv8 ONNX and Metadata

Use `scripts/exportOnnx.py` to export ONNX and generate metadata.

```bash
/home/Disk-6T/miniconda3/envs/AISentinel/bin/python scripts/exportOnnx.py \
  --model models/best.pt \
  --output models/best.onnx \
  --metadata models/best.metadata.json \
  --imgSize 640 \
  --debug
```

The script validates:

- YOLO task is `detect`,
- input image size is `640`,
- class names match the expected three classes,
- stride is `[8, 16, 32]`,
- forward output shape is `[1, 7, 8400]`,
- ONNX input name is `images`,
- ONNX output name is `output0`,
- ONNX graph does not contain `NonMaxSuppression`,
- ONNX Runtime zero-input output has no NaN or Inf,
- model SHA256 is written to metadata.

## Build TensorRT INT8 Engines

Build TensorRT INT8 engines for batch sizes 1 through 8:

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

Generated files:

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

The manifest records:

- model path,
- ONNX path,
- metadata path,
- model SHA256,
- TensorRT version,
- CUDA version,
- calibration cache path,
- engine path per batch,
- input/output shape per batch.

`perfTest` validates this manifest before running benchmarks to avoid accidentally using stale or mismatched engines.

## Run Full Benchmark

Run the full video pipeline for batch sizes 1 through 8:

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

Outputs:

```text
reports/metrics.csv
reports/performanceReport.md
```

`maxFrames=0` means the full input video is processed.

Read the full generated Markdown report here: [`reports/performanceReport.md`](reports/performanceReport.md).

## Useful Runtime Modes

### Decode-only

Use this to measure video decode throughput without TensorRT inference.

```bash
./build/perfTest \
  --video /path/to/video.mp4 \
  --decodeOnly \
  --maxFrames 10000
```

### Infer-only

Use this to validate TensorRT engine loading and dummy inference.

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

Use this to validate YOLO output parsing, coordinate restore, class-aware NMS, and clamp logic.

```bash
./build/perfTest \
  --metadata models/best.metadata.json \
  --postOnly \
  --confThreshold 0.25 \
  --nmsIouThreshold 0.45 \
  --maxDetections 300 \
  --debug
```

## CLI Reference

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

## Current RTX 3090 Benchmark Summary

Environment:

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3090 |
| Driver | 580.142 |
| CUDA Runtime | 12.6 |
| TensorRT | 10.7.0 |
| FFmpeg | 7.1.1 |
| OpenCV | 4.14.0-pre |

The full generated report is available at [`reports/performanceReport.md`](reports/performanceReport.md).

### End-to-end FPS by batch

```mermaid
xychart-beta
    title "End-to-end FPS by batch"
    x-axis "Batch size" [1, 2, 3, 4, 5, 6, 7, 8]
    y-axis "FPS" 780 --> 940
    bar [922.152, 886.169, 866.885, 823.610, 818.701, 817.400, 802.702, 811.190]
```

### Pure TensorRT inference equivalent FPS by batch

```mermaid
xychart-beta
    title "Pure inference equivalent FPS by batch"
    x-axis "Batch size" [1, 2, 3, 4, 5, 6, 7, 8]
    y-axis "FPS" 1000 --> 3000
    line [1271.0, 1832.4, 2355.4, 2259.1, 2428.5, 2599.6, 2610.9, 2858.2]
```

Full video benchmark metric table:

The table below intentionally separates **pipeline throughput** from **TensorRT-only GPU inference time**.

Definitions:

- `pipeline FPS`: end-to-end video pipeline throughput, computed from `frameCount / endToEndMs`.
- `pipeline ms/frame`: average pipeline throughput interval, computed from `avg endToEndMs / frameCount`. This is not strict per-frame residence latency.
- `TRT-only ms/batch`: CUDA event time around TensorRT `context->enqueueV3`, computed from `inferenceMs / batchCount`.
- `TRT-only ms/frame`: amortized model-only cost, computed from `TRT-only ms/batch / batchSize`.
- `TRT-only` metrics do **not** include decode, CUDA preprocessing, D2H copy, host output copy, CPU postprocessing, NMS, queue waiting, or CPU scheduling.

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

Important interpretation:

- Batch 1 has `TRT-only ms/frame < 1 ms` because this is only the INT8 TensorRT GPU execution time measured by CUDA events.
- Batch 1 full pipeline throughput interval is about `1.084438 ms/frame`, not `0.786787 ms/frame`.
- Batch 8 has `2.798508 ms/batch`; because one batch contains 8 frames, the amortized model-only cost is `2.798508 / 8 = 0.349813 ms/frame`.
- The amortized `TRT-only ms/frame` is not actual single-frame end-to-end latency.
- Pure TensorRT throughput improves with larger batch sizes, while single-stream end-to-end FPS decreases because the bottleneck is not TensorRT inference.

Conclusion from the current report:

- Best end-to-end single-stream FPS: **batch 1**.
- Best raw TensorRT throughput among tested batches: **batch 8**.
- Main full-pipeline bottleneck: non-TensorRT stages, especially frame supply, NVDEC decode, host-side processing, and pipeline synchronization.

## NVDEC Decode Limit Measurement

The current test video is:

| Item | Value |
|---|---|
| Codec | HEVC / H.265 Main |
| Resolution | 2560x1440 |
| Frame rate | 25 fps |
| Pixel format | yuvj420p |
| Decode path | FFmpeg CUDA / NVDEC |

### Aggregate decode FPS by concurrent process count

```mermaid
xychart-beta
    title "NVDEC aggregate decode FPS"
    x-axis "Concurrent decode processes" [1, 2, 4, 8]
    y-axis "FPS" 750 --> 1100
    bar [827.7, 1046.8, 1057.0, 1059.2]
```

Measured RTX 3090 decode throughput for this video:

| Concurrent decode processes | Total frames | Wall time | Aggregate decode FPS |
|---:|---:|---:|---:|
| 1 | 10000 | 12.081s | 827.7 |
| 2 | 20000 | 19.105s | 1046.8 |
| 4 | 40000 | 37.843s | 1057.0 |
| 8 | 80000 | 75.526s | 1059.2 |

A 4-process retest showed:

| Metric | Value |
|---|---:|
| Aggregate decode FPS | 1058.4 |
| Average decoder utilization | 97.2% |
| Max decoder utilization | 100.0% |

For the current HEVC 2560x1440 input, RTX 3090 NVDEC decode throughput is approximately:

```text
1050-1060 FPS
```

At 25 FPS per stream, this is roughly equivalent to 42 realtime 1440p25 HEVC streams in decode-only conditions. Real end-to-end deployments need additional headroom for demux, preprocessing, inference, postprocessing, memory bandwidth, and scheduling.

## Report Files

### [`reports/metrics.csv`](reports/metrics.csv)

Machine-readable metrics for each batch and run.

Key columns:

| Column | Meaning |
|---|---|
| `batchSize` | TensorRT batch size. |
| `runIndex` | Run index for this batch. |
| `frameCount` | Number of real frames processed. |
| `batchCount` | Number of inference batches. |
| `endToEndMs` | Full pipeline wall time, excluding init and warmup. |
| `fps` | `frameCount / endToEndMs`. |
| `avgInferenceMsPerBatch` | TensorRT-only CUDA event time per batch around `context->enqueueV3`; it excludes decode, preprocessing, D2H copy, CPU postprocessing, queues, and scheduling. |
| `decodeMs` | Decode thread lifetime. Includes waiting/backpressure. |
| `postprocessMs` | Postprocess thread lifetime. Includes waiting/backpressure. |
| `avgGpuUtil` | Average GPU utilization from NVML. |
| `avgPowerW` | Average power draw. |
| `detectionCount` | Total detections emitted. |
| `errorFrameCount` | Frames skipped due to invalid output. |

### [`reports/performanceReport.md`](reports/performanceReport.md)

Human-readable report with:

- test environment,
- model metadata,
- benchmark methodology,
- summary table,
- per-batch detailed results,
- detection sanity check,
- FPS interpretation,
- bottleneck analysis,
- NVDEC decode limit measurement,
- final conclusions.

## Timing Notes

The report contains both end-to-end timing and stage timing. They should not be summed directly.

Important details:

- `endToEndMs` is the main throughput boundary for full pipeline FPS.
- `inferenceMs` is measured with CUDA events around TensorRT enqueue execution.
- `preprocessMs` and `outputCopyMs` are also CUDA-stage measurements.
- `decodeMs` and `postprocessMs` are currently thread lifetime measurements and include queue waiting/backpressure.

This means `decodeMs ≈ endToEndMs` does not automatically prove decode active time equals the whole run. It means the decode thread stayed alive for most of the pipeline duration.

Recommended future metrics:

- `decodeActiveMs`,
- `decodeQueueWaitMs`,
- `postActiveMs`,
- `postQueueWaitMs`,
- `hostOutputAssignMs`,
- `queuePushWaitMs`,
- `queuePopWaitMs`,
- queue occupancy over time.

## GitHub Upload Notes

Large generated files should usually not be committed to a public GitHub repository.

Recommended to commit:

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

Usually avoid committing:

```text
build/
models/*.pt
models/*.onnx
engines/*.engine
engines/*.cache
*.log
.DS_Store
```

Reason:

- `.pt`, `.onnx`, and `.engine` files can be large.
- TensorRT engine files are hardware/software-version-specific.
- Build outputs and logs are reproducible artifacts.
- Public release of model weights may require license or data-policy review.

A future `.gitignore` should reflect this policy.

## Known Limitations

1. **Machine-specific paths**  
   Several dependency and data paths are currently local absolute paths. They must be updated for another machine.

2. **RTX 3090-focused configuration**  
   `CMAKE_CUDA_ARCHITECTURES` defaults to `86`, matching RTX 3090. Other GPUs should adjust this value.

3. **Fixed model assumptions**  
   The code validates a specific YOLOv8 detection model with 3 classes and output `[B,7,8400]`.

4. **CPU postprocessing**  
   YOLO output parsing and NMS currently run on CPU.

5. **Single inference thread**  
   The runtime benchmark uses one inference thread. Multi-stream or multi-context scheduling is not implemented.

6. **TensorRT engines are not portable**  
   Generated `.engine` files are tied to TensorRT version, CUDA version, GPU architecture, and sometimes driver behavior.

7. **Report stage timings require careful interpretation**  
   Some stage values include queue waiting and should not be interpreted as pure active compute time.

## Troubleshooting

### CMake cannot find FFmpeg

Set `PKG_CONFIG_PATH` explicitly:

```bash
export PKG_CONFIG_PATH=/usr/local/ffmpeg7/lib/pkgconfig:$PKG_CONFIG_PATH
```

Then rerun CMake.

### TensorRT libraries cannot be found at runtime

Check that the TensorRT library directory is in rpath or `LD_LIBRARY_PATH`:

```bash
export LD_LIBRARY_PATH=/home/Disk-6T/tensorrt/targets/x86_64-linux-gnu/lib:$LD_LIBRARY_PATH
```

### CUDA version mismatch

The project expects CUDA 12.6 by default:

```bash
/usr/local/cuda-12.6/bin/nvcc --version
```

If your default CUDA differs, pass:

```bash
-DCUDA_TOOLKIT_ROOT_DIR=/path/to/cuda
-DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc
```

### Video decode fails due to format checks

The decoder currently expects CUDA frames with:

- hardware format: `AV_PIX_FMT_CUDA`,
- software format: `NV12`,
- color range: full range,
- color space: BT.709.

If another video uses a different range or color space, validation may fail by design.

### Benchmark FPS seems lower at larger batch sizes

This is expected for the current single-stream full pipeline.

Check:

- `avg fps` means end-to-end FPS,
- `TRT-only ms/frame` means amortized TensorRT-only CUDA event time per frame, not end-to-end frame latency,
- GPU utilization drops at larger batch sizes, which indicates TensorRT is not the bottleneck.

## License

No license file is currently included. Add a license before publishing this repository publicly.

Common choices:

- MIT for permissive open source,
- Apache-2.0 for permissive open source with explicit patent grant,
- private/internal use if model/data licensing is unclear.
