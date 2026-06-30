# YOLOv8 TensorRT INT8 性能工具链代码审查修复 实现计划

> **面向智能体工作者：** 必需子技能：使用 subagent-driven-development（推荐）或 executing-plans 来逐任务实现此计划。步骤使用复选框（`- [ ]`）语法进行追踪。

**目标：** 修复代码审查报告 `docs/codeReview/260629_yoloTrtPerformance.md` 正文中列出的全部 3 High + 5 Medium + 4 Low（共 12 项）问题，并重跑完整验证刷新报告。注：原审查报告总览处写作 6 Medium，但正文实际列出 5 个 Medium，本计划按正文问题清单执行。

**架构：** 修复集中在 `perfPipeline.cpp`（计时口径、并发安全、真实帧数显式传递）、`inferRunner.cpp`/`gpuMonitor.cpp`/`reportWriter.cpp`/`postProcessor.cpp`（注释清理、采样精度、报告去重、错误帧统计）、`scripts/exportOnnx.py`（imgsz 取值鲁棒性）、`CMakeLists.txt`（rpath 变量化）。所有修复保持现有 `--debug` 控制约定，并按用户要求在关键路径每步增加详细日志。

**技术栈：** C++17、CUDA 12.6、TensorRT 10.7、FFmpeg 7.1、NVML、nlohmann/json、Python 3.10、Ultralytics 8.3.109。

---

## 全局实施规则

- 沿用原计划的所有规则：小驼峰命名、文件头（修改文件时版本号小版本 +0.1 并在 Description 说明改动）、不使用任何测试框架、不安排 Git 操作。
- 所有详细日志由 `--debug` 控制；不传 `--debug` 时只打印阶段开始、阶段成功、明确错误和报告路径。用户已选择“需要更详细的打印输出”，因此本次修复在关键路径每一步都补充 `logDebug` 状态输出（包括计时分解、真实帧数、异常标志、采样间隔、错误帧等）。
- 运行验证命令时，凡命令包含 `| grep`/`| tail` 等管道，先执行 `set -o pipefail`（或用 `bash -o pipefail -c '...'` 包裹），避免上游程序失败但被后续 grep/tail 掩盖。
- Python 环境仍使用 `/home/Disk-6T/miniconda3/envs/AISentinel/bin/python`，不新建环境。
- C++ 源文件仍由 `CMakeLists.txt` 显式列表管理，本次修复不新增源文件，故无需改源变量。
- 本计划假定 8 个 INT8 engine 与 manifest 已存在于 `engines/`（上一轮性能工具链构建产物），修复期间不重建 engine。
- Task 1 只修复代码审查指出的 `pendingException` 非原子读数据竞争；阻塞队列的完整取消/跨线程异常广播语义不在本次审查修复范围，如后续要做“异常后立即唤醒所有阻塞 push/pop”需单独设计。

## 涉及文件总览

| 文件 | 修复对应问题 |
|---|---|
| `src/perfPipeline.cpp` | High1 endToEndMs 计时、High2 真实帧数显式传递、High3 atomic 异常标志、Medium4 设计耦合注释、Medium8 sanity 语义注释、Low10 日志小数 |
| `src/inferRunner.cpp` | Medium6 误导注释、Low10 warmup 日志小数 |
| `src/gpuMonitor.cpp` / `include/gpuMonitor.h` | Medium7 可中断精确采样 + 详细采样日志 |
| `src/reportWriter.cpp` | Low9 总览/结论重复遍历合并 |
| `src/postProcessor.cpp` / `include/postProcessor.h` | Medium5 errorFrameCount 实现（NaN/Inf 帧统计） |
| `src/perfTestMain.cpp` | Medium5 postOnly 自检适配新 process 签名 |
| `scripts/exportOnnx.py` | Low11 imgsz 取值鲁棒性（多来源回退） |
| `CMakeLists.txt` | Low12 rpath 用变量而非硬编码绝对路径 |

## 执行依赖（供 subagent-driven-development 调度）

- Task 1 必须先完成，因为 Task 5 会再次修改 `src/perfPipeline.cpp` 中 Task 1 重写后的 `postProcessThread`。
- Task 5 依赖 Task 1；不要让 Task 1 与 Task 5 并行修改 `src/perfPipeline.cpp`。
- Task 2、Task 3、Task 4、Task 6 互不共享写入文件，可在 Task 1 之外并行执行。
- Task 7 依赖 Task 1-6 全部构建与短验证通过后再执行。
- 推荐 writeScopes：Task 1=`src/perfPipeline.cpp`；Task 2=`src/inferRunner.cpp`；Task 3=`include/gpuMonitor.h,src/gpuMonitor.cpp`；Task 4=`src/reportWriter.cpp`；Task 5=`include/postProcessor.h,src/postProcessor.cpp,src/perfPipeline.cpp,src/perfTestMain.cpp`；Task 6=`scripts/exportOnnx.py,CMakeLists.txt`；Task 7=`reports/**`。

---

### Task 1: perfPipeline 计时口径、并发安全与真实帧数修复

**目标：** `runOnce` 的 `endToEndMs` 只度量流水线段（不含 init/warmup），异常退出标志改为 `std::atomic<bool>`，尾 batch 真实帧数由 inferThread 显式写入 `BatchResult::realFrameCount` 并被 postProcessor 直接信任，移除脆弱的去重推断；同时补全关键路径详细日志。

**涉及的文件：**

- `src/perfPipeline.cpp` — 计时、并发、真实帧数、日志。

------

- [ ] Step 1 — 实现

修改 `src/perfPipeline.cpp`。版本号 1.0 → 1.1，Description 追加“修复 endToEndMs 计时口径、异常标志原子化、真实帧数显式传递、补充详细日志”。文件顶部确保显式包含 `#include <atomic>`、`#include <iomanip>`、`#include <mutex>`、`#include <sstream>`，避免依赖间接 include。

1. `RunState` 增加 `std::atomic<bool> hasException{false};`，`setException` 中置位；`pendingException` 仍由锁保护供 rethrow。三处线程循环顶部的 `if (state.pendingException) break;` 改为读原子标志。

`RunState` 修改为：

```cpp
struct RunState {
    PerfTestConfig config;
    ModelMetadata metadata;
    int batchSize = 0;

    // 阶段累计耗时
    double decodeMs = 0.0;
    double preprocessMs = 0.0;
    double inferenceMs = 0.0;
    double outputCopyMs = 0.0;
    double postprocessMs = 0.0;

    int frameCount = 0;
    int batchCount = 0;
    int detectionCount = 0;
    int errorFrameCount = 0;
    std::vector<Detection> detections;

    // 线程间异常：用原子标志做快速退出，exception_ptr 由锁保护供主线程 rethrow
    std::atomic<bool> hasException{false};
    std::exception_ptr pendingException;
    std::mutex exceptionMutex;

    void setException(const char* where) {
        std::lock_guard<std::mutex> lock(exceptionMutex);
        if (!pendingException) {
            logError(std::string("pipeline exception in ") + where);
            pendingException = std::current_exception();
            hasException.store(true);
        }
    }
};
```

2. `decodeThread` 循环顶部改读原子标志，并在开头加日志：

```cpp
void decodeThread(RunState& state, BoundedQueue<GpuFrame>& queue, AVBufferRef* sharedHwCtx) {
    try {
        CUcontext ctx = sharedCudaContext(sharedHwCtx);
        CUresult rc = cuCtxSetCurrent(ctx);
        if (rc != CUDA_SUCCESS) {
            throw std::runtime_error("decodeThread cuCtxSetCurrent failed: " + std::to_string(rc));
        }
        logDebug("decodeThread started, maxFrames=" + std::to_string(state.config.maxFrames));
        auto t0 = std::chrono::steady_clock::now();
        VideoDecoder decoder(state.config.video, state.config.maxFrames, state.config.debug, sharedHwCtx);
        decoder.open();
        GpuFrame frame;
        while (true) {
            if (state.hasException.load()) {
                logDebug("decodeThread exiting due to exception flag");
                break;
            }
            if (!decoder.readFrame(frame)) {
                break;
            }
            queue.push(frame);
            if (state.config.maxFrames > 0 && static_cast<int>(frame.frameId + 1) >= state.config.maxFrames) {
                logDebug("decodeThread reached maxFrames=" + std::to_string(state.config.maxFrames));
                break;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        state.decodeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        logDebug("decodeThread done, decoded frameId up to " + std::to_string(frame.frameId) +
                 " decodeMs=" + fmtMs(state.decodeMs));
    } catch (...) {
        state.setException("decodeThread");
    }
    queue.close();
}
```

3. `inferThread` 循环顶部改读原子标志；尾 batch 分支显式记录补齐前真实帧数写入 `result.realFrameCount`，删除误导注释；增加日志。注意：`fmtMs` 必须定义在匿名命名空间内、`decodeThread` 首次使用之前（见第 7 点），避免 C++ 未声明编译错误。

```cpp
void inferThread(RunState& state, BoundedQueue<GpuFrame>& inQueue, BoundedQueue<BatchResult>& outQueue,
                 InferRunner& runner, AVBufferRef* sharedHwCtx) {
    try {
        CUcontext ctx = sharedCudaContext(sharedHwCtx);
        CUresult rc = cuCtxSetCurrent(ctx);
        if (rc != CUDA_SUCCESS) {
            throw std::runtime_error("inferThread cuCtxSetCurrent failed: " + std::to_string(rc));
        }
        logDebug("inferThread started, batchSize=" + std::to_string(state.batchSize));
        std::vector<GpuFrame> batch;
        batch.reserve(state.batchSize);
        while (true) {
            if (state.hasException.load()) {
                logDebug("inferThread exiting due to exception flag");
                break;
            }
            GpuFrame frame;
            if (!inQueue.pop(frame)) {
                break;
            }
            batch.push_back(frame);
            if (static_cast<int>(batch.size()) == state.batchSize) {
                BatchResult result = runner.inferBatch(batch, nullptr);
                result.batchId = state.batchCount;
                // 满 batch：真实帧数 = batchSize（inferBatch 已设 result.realFrameCount=batchSize）
                result.frameIds.clear();
                for (const auto& f : batch) {
                    result.frameIds.push_back(f.frameId);
                }
                state.preprocessMs += result.preprocessMs;
                state.inferenceMs += result.inferenceMs;
                state.outputCopyMs += result.outputCopyMs;
                ++state.batchCount;
                logDebug("inferThread emitted full batch " + std::to_string(result.batchId) +
                         " realFrameCount=" + std::to_string(result.realFrameCount));
                outQueue.push(std::move(result));
                batch.clear();
            }
        }
        // 尾帧不足 batch：复制最后一帧补齐，但真实帧数显式记录为补齐前的数量；
        // 若因异常标志退出循环，不再 flush 尾 batch，避免异常路径继续向下游队列写入。
        if (!state.hasException.load() && !batch.empty()) {
            int realFrames = static_cast<int>(batch.size()); // 补齐前真实帧数
            while (static_cast<int>(batch.size()) < state.batchSize) {
                batch.push_back(batch.back());
            }
            BatchResult result = runner.inferBatch(batch, nullptr);
            result.batchId = state.batchCount;
            result.realFrameCount = realFrames; // 真实帧数，postProcessor 直接信任，无需去重推断
            result.frameIds.clear();
            for (const auto& f : batch) {
                result.frameIds.push_back(f.frameId);
            }
            state.preprocessMs += result.preprocessMs;
            state.inferenceMs += result.inferenceMs;
            state.outputCopyMs += result.outputCopyMs;
            ++state.batchCount;
            logDebug("inferThread emitted tail batch " + std::to_string(result.batchId) +
                     " realFrameCount=" + std::to_string(realFrames) +
                     " paddedTo=" + std::to_string(state.batchSize));
            outQueue.push(std::move(result));
            batch.clear();
        }
        logDebug("inferThread done, batchCount=" + std::to_string(state.batchCount) +
                 " preprocessMs=" + fmtMs(state.preprocessMs) +
                 " inferenceMs=" + fmtMs(state.inferenceMs) +
                 " outputCopyMs=" + fmtMs(state.outputCopyMs));
    } catch (...) {
        state.setException("inferThread");
    }
    outQueue.close();
}
```

4. `postProcessThread` 循环顶部改读原子标志；删除去重推断，直接信任 `result.realFrameCount`；`state.frameCount += result.realFrameCount`。增加日志。

```cpp
void postProcessThread(RunState& state, BoundedQueue<BatchResult>& inQueue) {
    try {
        PostProcessOptions opts;
        opts.confThreshold = state.config.confThreshold;
        opts.nmsIouThreshold = state.config.nmsIouThreshold;
        opts.maxDetections = state.config.maxDetections;
        opts.debug = state.config.debug;
        PostProcessor pp(opts, state.metadata);

        logDebug("postProcessThread started");
        auto t0 = std::chrono::steady_clock::now();
        BatchResult result;
        while (true) {
            if (state.hasException.load()) {
                logDebug("postProcessThread exiting due to exception flag");
                break;
            }
            if (!inQueue.pop(result)) {
                break;
            }
            // 真实帧数由 inferThread 显式写入，直接信任，不再做去重推断
            std::vector<Detection> dets = pp.process(result);
            state.frameCount += result.realFrameCount;
            state.detectionCount += static_cast<int>(dets.size());
            for (const auto& d : dets) {
                if (state.detections.size() < 10) {
                    state.detections.push_back(d);
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        state.postprocessMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        logDebug("postProcessThread done, frameCount=" + std::to_string(state.frameCount) +
                 " detectionCount=" + std::to_string(state.detectionCount) +
                 " postprocessMs=" + fmtMs(state.postprocessMs));
    } catch (...) {
        state.setException("postProcessThread");
    }
}
```

5. `runOnce` 计时口径修复：`pipelineStart` 取在三条业务线程启动之前（紧接 monitor.start() 之后），`pipelineEnd` 取在三条线程 join 之后；`endToEndMs = pipelineEnd - pipelineStart`，不再包含 init/warmup。同时补充 Medium4 设计耦合注释与详细日志。`runStart` 删除。

`runOnce` 修改为（只展示从 `auto runStart` 处到 `monitor.stop()` 之间的段落；其余不变）：

```cpp
    std::string enginePath = enginePathForBatch(manifest, batchSize);

    // 设计说明（代码审查 Medium4）：InferRunner 在主线程完成 load+warmup，随后被 inferThread
    // 跨线程复用（同一 CUDA stream）。load/warmup 完成于线程启动前、runner 销毁于 join 后，
    // 时序安全；此处显式记录，便于未来引入多推理线程时复核。
    InferRunner runner(enginePath, metadata, batchSize, config.debug);
    auto initStart = std::chrono::steady_clock::now();
    runner.load();
    auto initEnd = std::chrono::steady_clock::now();
    double initMs = std::chrono::duration<double, std::milli>(initEnd - initStart).count();

    auto warmupStart = std::chrono::steady_clock::now();
    runner.warmup(config.warmupBatches);
    auto warmupEnd = std::chrono::steady_clock::now();
    double warmupMs = std::chrono::duration<double, std::milli>(warmupEnd - warmupStart).count();

    logInfo("run batch=" + std::to_string(batchSize) + " run=" + std::to_string(runIndex) +
            " initMs=" + fmtMs(initMs) + " warmupMs=" + fmtMs(warmupMs));

    BoundedQueue<GpuFrame> gpuFrameQueue(32, "gpuFrameQueue", config.debug);
    BoundedQueue<BatchResult> batchResultQueue(8, "batchResultQueue", config.debug);

    GpuMonitor monitor(config.debug);
    monitor.start();

    // 计时口径（代码审查 High1）：endToEndMs 只度量流水线段（解码开始 -> 最后真实帧后处理完成），
    // 不含 init/warmup，保证 fps = frameCount / (endToEndMs/1000) 反映纯处理吞吐。
    auto pipelineStart = std::chrono::steady_clock::now();
    std::thread decodeTd(decodeThread, std::ref(state), std::ref(gpuFrameQueue), sharedHwCtx);
    std::thread inferTd(inferThread, std::ref(state), std::ref(gpuFrameQueue),
                        std::ref(batchResultQueue), std::ref(runner), sharedHwCtx);
    std::thread postTd(postProcessThread, std::ref(state), std::ref(batchResultQueue));

    decodeTd.join();
    inferTd.join();
    postTd.join();
    auto pipelineEnd = std::chrono::steady_clock::now();

    monitor.stop();
    GpuMetricsSummary gpu = monitor.summary();
    double endToEndMs = std::chrono::duration<double, std::milli>(pipelineEnd - pipelineStart).count();
    logDebug("pipelineStart/pipelineEnd timing batch=" + std::to_string(batchSize) +
             " run=" + std::to_string(runIndex) +
             " initMs=" + fmtMs(initMs) +
             " warmupMs=" + fmtMs(warmupMs) +
             " endToEndMs=" + fmtMs(endToEndMs));

    if (state.pendingException) {
        std::rethrow_exception(state.pendingException);
    }
```

`runOnce` 末尾 `logInfo("run done ...")` 的小数化（Low10）：

```cpp
    logInfo("run done batch=" + std::to_string(batchSize) + " run=" + std::to_string(runIndex) +
            " frameCount=" + std::to_string(metrics.frameCount) +
            " batchCount=" + std::to_string(metrics.batchCount) +
            " endToEndMs=" + fmtMs(metrics.endToEndMs) +
            " fps=" + fmtMs(metrics.fps) +
            " gpuSampleCount=" + std::to_string(gpu.sampleCount) +
            " detections=" + std::to_string(metrics.detectionCount));
```

6. `runPerformanceTest` 中 sanityDetections 取值处补 Medium8 语义注释，并增加日志说明来源 run：

```cpp
    for (int batch = config.batchMin; batch <= config.batchMax; ++batch) {
        for (int run = 0; run < config.runs; ++run) {
            RunOutcome outcome = runOnce(batch, run, config, metadata, result.manifest, sharedHwCtx);
            result.runs.push_back(outcome.metrics);
            // 代码审查 Medium8：sanityDetections 取“第一个产生检测的 run”的前 10 个检测，
            // 作为抽样 sanity（通常为 batch1 run0）。语义：代表性抽样，非全局前 10。
            if (result.sanityDetections.empty() && !outcome.detections.empty()) {
                result.sanityDetections = std::move(outcome.detections);
                logDebug("sanityDetections taken from batch=" + std::to_string(batch) +
                         " run=" + std::to_string(run) +
                         " count=" + std::to_string(result.sanityDetections.size()));
            }
        }
    }
```

7. 在匿名命名空间内、`decodeThread` 之前增加 `fmtMs` 辅助函数（Low10，保留 3 位小数）：

```cpp
std::string fmtMs(double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << v;
    return os.str();
}
```

并确保文件顶部已显式补上 `#include <atomic>`、`#include <iomanip>`、`#include <mutex>`、`#include <sstream>`（若未包含则补上）。

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过，无 error

$ ./build/perfTest \
  --video /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 \
  --engineDir engines --metadata models/best.metadata.json \
  --batchMin 8 --batchMax 8 --runs 1 --maxFrames 100 --warmupBatches 10 \
  --confThreshold 0.25 --nmsIouThreshold 0.45 --maxDetections 300 \
  --reportDir /tmp/fix1 --debug 2>&1 | grep -vE "TensorRT\]" | grep -iE "run batch=|run done|inferThread emitted|inferThread done|decodeThread done|postProcessThread done|pipelineStart/pipelineEnd|ERROR"
# 预期：运行无异常，输出 full batch 与 tail batch 日志；tail batch realFrameCount=4 paddedTo=8；输出 pipelineStart/pipelineEnd timing 日志
```

校验 endToEndMs 不再含 init/warmup：

```bash
$ /home/Disk-6T/miniconda3/envs/AISentinel/bin/python - <<'PY'
import csv
rows=list(csv.DictReader(open('/tmp/fix1/metrics.csv')))
r=rows[0]
print('initMs',r['initMs'],'warmupMs',r['warmupMs'],'endToEndMs',r['endToEndMs'],'fps',r['fps'])
print('frameCount',r['frameCount'],'batchCount',r['batchCount'])
PY
# 预期：frameCount=100；batchCount=13；endToEndMs 约为纯处理耗时（100帧/batch8，应在几百 ms 量级，不再被 init+warmup 拉高）
```

✅ **完成的标志：** 构建通过；batch8 短跑 100 帧无异常退出；CSV `frameCount=100` 且 `batchCount=13`；debug 日志含 `inferThread emitted tail batch ... realFrameCount=4 paddedTo=8`、`pipelineStart/pipelineEnd timing ...`、线程完成日志；`endToEndMs` 不再包含 init/warmup。

------

### Task 2: inferRunner 注释清理与日志小数化

**目标：** 删除 `load()` 末尾与实现不符的误导注释（Medium6），warmup 日志毫秒保留小数（Low10）。

**涉及的文件：**

- `src/inferRunner.cpp` — 注释与日志。

------

- [ ] Step 1 — 实现

修改 `src/inferRunner.cpp`。版本号 1.0 → 1.1，Description 追加“清理 load 误导注释、warmup 日志小数化”。

1. `load()` 末尾注释替换为实际做法：

```cpp
    if (!stream_) {
        checkCuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
        ownsStream_ = true;
    }

    // engine/context 必须存活到 warmup/infer，转移所有权到裸指针成员，析构时 delete。
    // runtime 生命周期保持原实现不变；本任务只清理 engine/context 的误导注释，不扩展改动范围。
    runtime.release();
    engine_ = engine.release();
    context_ = context.release();
    logDebug("InferRunner loaded: engine/context retained, ownsStream=" +
             std::string(ownsStream_ ? "true" : "false"));
```

2. `warmup` 日志小数化。在 `src/inferRunner.cpp` 的匿名命名空间内、`InferRunner::warmup` 首次使用之前增加 `fmtMs`（与 perfPipeline 同样的实现，避免跨文件依赖），并补 `#include <iomanip>`、`#include <sstream>`：

```cpp
std::string fmtMs(double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << v;
    return os.str();
}
```

warmup 末尾：

```cpp
    float elapsed = timer.elapsedMs();
    logInfo("warmup done: " + std::to_string(warmupBatches) + " batches in " + fmtMs(elapsed) + " ms");
```

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build --target perfTest -j$(nproc)
# 预期：构建通过

$ ./build/perfTest --metadata models/best.metadata.json --engineDir engines \
  --batchMin 1 --batchMax 1 --runs 1 --inferOnly --warmupBatches 10 --debug 2>&1 | grep -vE "TensorRT\]" | grep -iE "loaded|warmup done|dummy inference passed"
# 预期：输出 warmup done ... in XX.XXX ms（带小数），InferRunner loaded 日志，dummy inference passed
```

✅ **完成的标志：** 构建通过；inferOnly 仍正常；warmup 日志毫秒带小数；load 末尾无“static 容器保活”等误导注释残留。

------

### Task 3: GpuMonitor 可中断精确采样与详细日志

**目标：** 采样线程用 `std::condition_variable` + `wait_until` 实现精确 200ms 且可被 `stop()` 立即唤醒（Medium7），并在 debug 模式按“前 10 个样本 + 每 50 个样本”节流打印详细采样日志，避免完整长跑时日志爆炸。

**涉及的文件：**

- `include/gpuMonitor.h` — 增加 condition_variable 与互斥量成员。
- `src/gpuMonitor.cpp` — 采样循环与 stop 实现。

------

- [ ] Step 1 — 实现

1. `include/gpuMonitor.h` 版本号 1.0 → 1.1，Description 追加“采样改为 condition_variable 可中断精确等待”。私有成员增加 `std::mutex cvMutex_;` 和 `std::condition_variable cv_;`，并 `#include <condition_variable>` 和 `#include <mutex>` 与 `#include <vector>`：

```cpp
#pragma once

#include "metrics.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

class GpuMonitor {
public:
    explicit GpuMonitor(bool debug);
    ~GpuMonitor();

    GpuMonitor(const GpuMonitor&) = delete;
    GpuMonitor& operator=(const GpuMonitor&) = delete;

    void start();
    void stop();
    GpuMetricsSummary summary() const;

private:
    struct Sample {
        unsigned int gpuUtil;
        unsigned int memUtil;
        unsigned long long memUsedBytes;
        unsigned int powerMw;
        unsigned int tempC;
    };

    void sampleOnce(Sample& out);
    void sampleLoop();

    bool debug_;
    std::vector<Sample> samples_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    bool initialized_ = false;
    std::mutex cvMutex_;
    std::condition_variable cv_;
};
```

2. `src/gpuMonitor.cpp` 版本号 1.0 → 1.1，Description 追加“采样用 cv wait_until 精确可中断等待”。`sampleLoop` 用 `cv_.wait_until` 替换 10× 拼接 sleep；`stop` 中 `notify_all` 唤醒：

```cpp
void GpuMonitor::sampleLoop() {
    Sample s{};
    size_t logged = samples_.size(); // start() 已同步写入首样本，线程日志从后续样本编号继续
    auto nextDeadline = std::chrono::steady_clock::now();
    while (running_.load()) {
        bool sampled = false;
        try {
            sampleOnce(s);
            sampled = true;
        } catch (const std::exception& e) {
            logError(std::string("GPU sample failed: ") + e.what());
        }
        if (sampled && running_.load()) {
            samples_.push_back(s);
            ++logged;
            if (debug_ && (logged <= 10 || logged % 50 == 0)) {
                logDebug("GPU sample[" + std::to_string(logged) +
                         "] gpuUtil=" + std::to_string(s.gpuUtil) +
                         " memUtil=" + std::to_string(s.memUtil) +
                         " memUsedMb=" + std::to_string(s.memUsedBytes / (1024ULL * 1024ULL)) +
                         " powerW=" + std::to_string(s.powerMw / 1000.0) +
                         " tempC=" + std::to_string(s.tempC));
            }
        }
        // 精确等待 kSampleInterval，且可被 stop() 立即唤醒；采样失败不写入旧样本/脏样本。
        nextDeadline += kSampleInterval;
        std::unique_lock<std::mutex> lock(cvMutex_);
        cv_.wait_until(lock, nextDeadline, [this] { return !running_.load(); });
    }
    logDebug("GPU sampleLoop exiting, total samples=" + std::to_string(samples_.size()));
}
```

`stop` 增加 notify：

```cpp
void GpuMonitor::stop() {
    if (thread_.joinable()) {
        running_.store(false);
        cv_.notify_all();
        thread_.join();
        logDebug("GpuMonitor stopped, sampleCount=" + std::to_string(samples_.size()));
    }
    if (initialized_) {
        nvmlShutdown();
        initialized_ = false;
    }
}
```

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build --target perfTest -j$(nproc)
# 预期：构建通过

$ ./build/perfTest --selfCheck --debug 2>&1 | grep -iE "GPU sample\[|sampleLoop exiting|GpuMonitor stopped|NVML self check passed"
# 预期：输出采样日志、sampleLoop exiting、GpuMonitor stopped，sampleCount>0，无死锁（selfCheck 退出码 0）
```

✅ **完成的标志：** 构建通过；selfCheck 退出码 0（无死锁）；debug 日志含 `sampleLoop exiting` 与 `GpuMonitor stopped`，sampleCount>0。

------

### Task 4: reportWriter 总览/结论重复遍历合并

**目标：** 消除 `writeMarkdown` 中总览表与结论对 `avgGpuUtil` 的重复遍历（Low9），一次性计算每个 batch 的汇总指标并复用。

**涉及的文件：**

- `src/reportWriter.cpp` — 总览与结论。

------

- [ ] Step 1 — 实现

修改 `src/reportWriter.cpp`。版本号 1.0 → 1.1，Description 追加“总览/结论汇总指标合并计算”。

在 `writeMarkdown` 中，先计算每个 batch 的 `BatchSummary` 结构并复用于总览表与结论。替换原总览表循环与结论循环为：

```cpp
    struct BatchSummary {
        int batch = 0;
        size_t runs = 0;
        double avgFps = 0.0;
        double minFps = 1e18;
        double maxFps = -1e18;
        double avgEndToEndMs = 0.0;
        double avgInferPerBatch = 0.0;
        double avgGpuUtil = 0.0;
        double maxMemUsedMb = 0.0;
        double avgLatency = 0.0;
    };

    std::vector<BatchSummary> summaries;
    for (const auto& [batch, list] : grouped) {
        BatchSummary bs;
        bs.batch = batch;
        bs.runs = list.size();
        for (const auto& r : list) {
            bs.avgFps += r.fps;
            bs.avgEndToEndMs += r.endToEndMs;
            bs.avgInferPerBatch += r.avgInferenceMsPerBatch;
            bs.avgGpuUtil += r.gpu.avgGpuUtil;
            bs.avgLatency += r.avgLatencyMsPerFrame;
            bs.minFps = std::min(bs.minFps, r.fps);
            bs.maxFps = std::max(bs.maxFps, r.fps);
            bs.maxMemUsedMb = std::max(bs.maxMemUsedMb, r.gpu.maxMemUsedMb);
        }
        if (!list.empty()) {
            bs.avgFps /= list.size();
            bs.avgEndToEndMs /= list.size();
            bs.avgInferPerBatch /= list.size();
            bs.avgGpuUtil /= list.size();
            bs.avgLatency /= list.size();
        }
        summaries.push_back(bs);
    }

    out << "## 总览表\n\n";
    out << "| batch | runs | avg fps | min fps | max fps | avg endToEndMs | avg inferMs/batch | avg GPU util | max memUsedMb |\n";
    out << "|---|---|---|---|---|---|---|---|---|\n";
    for (const auto& bs : summaries) {
        out << "| " << bs.batch << " | " << bs.runs << " | " << fmt(bs.avgFps)
            << " | " << fmt(bs.minFps) << " | " << fmt(bs.maxFps) << " | "
            << fmt(bs.avgEndToEndMs) << " | " << fmt(bs.avgInferPerBatch) << " | "
            << fmt(bs.avgGpuUtil) << " | " << fmt(bs.maxMemUsedMb) << " |\n";
    }
    out << "\n";
```

结论章节复用 `summaries`：

```cpp
    out << "## 结论\n\n";
    if (!summaries.empty()) {
        const BatchSummary* bestFps = &summaries[0];
        const BatchSummary* bestLatency = &summaries[0];
        const BatchSummary* bestGpu = &summaries[0];
        for (const auto& bs : summaries) {
            if (bs.avgFps > bestFps->avgFps) bestFps = &bs;
            if (bs.avgLatency < bestLatency->avgLatency) bestLatency = &bs;
            if (bs.avgGpuUtil > bestGpu->avgGpuUtil) bestGpu = &bs;
        }
        out << "- 最高 avg fps 的 batch: " << bestFps->batch << " (" << fmt(bestFps->avgFps) << " fps)\n";
        out << "- 最低 avg latency 的 batch: " << bestLatency->batch << " (" << fmt(bestLatency->avgLatency) << " ms/frame)\n";
        out << "- GPU util 最高的 batch: " << bestGpu->batch << " (" << fmt(bestGpu->avgGpuUtil) << "%)\n";
    }
    out << "- 说明：阶段累计耗时（decode/preprocess/inference/outputCopy/postprocess）为并行流水线各阶段独立计时，"
        << "不可相加为 endToEndMs。\n";
```

（`avgOf` 仍保留供其它可能用途；若仅此处使用可保留不删，避免无关重构。）

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build --target perfTest -j$(nproc)
# 预期：构建通过

$ ./build/perfTest --metadata models/best.metadata.json --engineDir engines --reportDir /tmp/fix4 --selfCheck --debug 2>&1 | grep -iE "report writer self check passed"
$ grep -E "^## " /tmp/fix4/performanceReport.md
# 预期：report writer self check passed；Markdown 7 章节齐全
```

✅ **完成的标志：** 构建通过；reportWriter selfCheck 通过；Markdown 章节齐全；总览表与结论数值一致（无重复遍历）。

------

### Task 5: postProcessor errorFrameCount 实现

**目标：** 在后处理中对每帧输出做 NaN/Inf 检查，命中则计为错误帧并跳过该帧检测（Medium5），通过 out 参数 `errorFrameCount` 返回，pipeline 累计到 `RunState.errorFrameCount`，最终写入 CSV。本方案采用逐帧完整有限值扫描，成本计入 `postprocessMs`；若后续正式报告显示后处理成本明显异常，再单独优化为解析循环内顺手检查。

**涉及的文件：**

- `include/postProcessor.h` — process 增加 out 参数。
- `src/postProcessor.cpp` — NaN/Inf 检查实现。
- `src/perfPipeline.cpp` — postProcessThread 调用适配、累计 errorFrameCount。
- `src/perfTestMain.cpp` — postOnly 自检调用适配。

------

- [ ] Step 1 — 实现

1. `include/postProcessor.h` 版本号 1.0 → 1.1，Description 追加“process 输出错误帧数”。`process` 签名增加 out 参数：

```cpp
    // process 解析 batch 输出；errorFrameCount 输出该 batch 内含 NaN/Inf 的帧数（这些帧被跳过）。
    std::vector<Detection> process(const BatchResult& result, int& errorFrameCount);
```

2. `src/postProcessor.cpp` 版本号 1.0 → 1.1，Description 追加“NaN/Inf 帧统计”。`process` 实现增加 out 参数与逐帧 NaN/Inf 检查（使用 `std::isfinite`，`<cmath>` 已存在）：

```cpp
std::vector<Detection> PostProcessor::process(const BatchResult& result, int& errorFrameCount) {
    std::vector<Detection> allDetections;
    errorFrameCount = 0;
    if (result.realFrameCount <= 0) {
        return allDetections;
    }

    const int anchors = modelAnchorCount;
    const int channels = modelOutputChannels; // 7
    const size_t perFrame = static_cast<size_t>(channels) * anchors;
    const float* base = result.hostOutput.data();
    size_t available = result.hostOutput.size();

    logDebug("postprocess batch " + std::to_string(result.batchId) +
             " realFrameCount=" + std::to_string(result.realFrameCount));

    for (int b = 0; b < result.realFrameCount; ++b) {
        if (result.letterboxParams.size() <= static_cast<size_t>(b)) {
            throw std::runtime_error("BatchResult missing letterbox params for frame " + std::to_string(b));
        }
        const LetterboxParams& lb = result.letterboxParams[b];
        if (static_cast<size_t>(b) * perFrame + perFrame > available) {
            throw std::runtime_error("BatchResult hostOutput too small for frame " + std::to_string(b));
        }
        const float* frameOut = base + b * perFrame;

        // 逐帧 NaN/Inf 检查：命中则计为错误帧并跳过该帧检测
        bool frameBad = false;
        for (size_t k = 0; k < perFrame; ++k) {
            float v = frameOut[k];
            if (!std::isfinite(v)) {
                frameBad = true;
                break;
            }
        }
        if (frameBad) {
            ++errorFrameCount;
            int64_t frameId = (static_cast<size_t>(b) < result.frameIds.size()) ? result.frameIds[b] : b;
            logWarn("frame " + std::to_string(frameId) + " output contains NaN/Inf, skipped");
            continue;
        }

        std::vector<Candidate> candidates;
        for (int a = 0; a < anchors; ++a) {
            float cx = frameOut[0 * anchors + a];
            float cy = frameOut[1 * anchors + a];
            float w = frameOut[2 * anchors + a];
            float h = frameOut[3 * anchors + a];

            float bestScore = -1.0f;
            int bestClass = -1;
            for (int c = 0; c < modelClassCount; ++c) {
                float score = frameOut[(4 + c) * anchors + a];
                if (score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }
            if (bestClass < 0 || bestScore < options_.confThreshold) {
                continue;
            }

            float x1L = cx - w / 2.0f;
            float y1L = cy - h / 2.0f;
            float x2L = cx + w / 2.0f;
            float y2L = cy + h / 2.0f;
            float x1 = (x1L - lb.padX) / lb.scale;
            float y1 = (y1L - lb.padY) / lb.scale;
            float x2 = (x2L - lb.padX) / lb.scale;
            float y2 = (y2L - lb.padY) / lb.scale;
            x1 = std::max(0.0f, std::min(x1, static_cast<float>(lb.originalWidth)));
            y1 = std::max(0.0f, std::min(y1, static_cast<float>(lb.originalHeight)));
            x2 = std::max(0.0f, std::min(x2, static_cast<float>(lb.originalWidth)));
            y2 = std::max(0.0f, std::min(y2, static_cast<float>(lb.originalHeight)));

            candidates.push_back({bestClass, bestScore, x1, y1, x2, y2});
        }
        logDebug("frame[" + std::to_string(b) + "] candidates=" + std::to_string(candidates.size()));

        // class-aware NMS
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& l, const Candidate& r) { return l.confidence > r.confidence; });
        std::vector<char> suppressed(candidates.size(), 0);
        std::vector<Candidate> kept;
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (suppressed[i]) {
                continue;
            }
            kept.push_back(candidates[i]);
            for (size_t j = i + 1; j < candidates.size(); ++j) {
                if (suppressed[j] || candidates[j].classId != candidates[i].classId) {
                    continue;
                }
                if (iou(candidates[i], candidates[j]) > options_.nmsIouThreshold) {
                    suppressed[j] = 1;
                }
            }
        }
        logDebug("frame[" + std::to_string(b) + "] afterNms=" + std::to_string(kept.size()));

        int64_t frameId = (static_cast<size_t>(b) < result.frameIds.size()) ? result.frameIds[b] : b;
        for (const auto& c : kept) {
            Detection d;
            d.frameId = frameId;
            d.classId = c.classId;
            d.confidence = c.confidence;
            d.x1 = c.x1;
            d.y1 = c.y1;
            d.x2 = c.x2;
            d.y2 = c.y2;
            allDetections.push_back(d);
        }
    }

    // 全局按 confidence 降序，限制 maxDetections
    std::sort(allDetections.begin(), allDetections.end(),
              [](const Detection& l, const Detection& r) { return l.confidence > r.confidence; });
    if (static_cast<int>(allDetections.size()) > options_.maxDetections) {
        allDetections.resize(options_.maxDetections);
    }

    int preview = static_cast<int>(std::min<size_t>(5, allDetections.size()));
    for (int i = 0; i < preview; ++i) {
        const Detection& d = allDetections[i];
        logDebug("detection[" + std::to_string(i) + "] frame=" + std::to_string(d.frameId) +
                 " class=" + std::to_string(d.classId) + " conf=" + std::to_string(d.confidence) +
                 " xyxy=(" + std::to_string(d.x1) + "," + std::to_string(d.y1) + "," +
                 std::to_string(d.x2) + "," + std::to_string(d.y2) + ")");
    }

    return allDetections;
}
```

3. `src/perfPipeline.cpp` `postProcessThread` 调用适配（Task 1 已重写过该函数，此处仅改 process 调用与累计）。把：

```cpp
            std::vector<Detection> dets = pp.process(result);
            state.frameCount += result.realFrameCount;
```

改为：

```cpp
            int batchErrors = 0;
            std::vector<Detection> dets = pp.process(result, batchErrors);
            state.errorFrameCount += batchErrors;
            state.frameCount += result.realFrameCount;
            logDebug("postProcessThread batch " + std::to_string(result.batchId) +
                     " realFrameCount=" + std::to_string(result.realFrameCount) +
                     " errorFrames=" + std::to_string(batchErrors) +
                     " detections=" + std::to_string(dets.size()));
```

4. `src/perfTestMain.cpp` `postProcessorSelfCheck` 调用适配。把：

```cpp
    std::vector<Detection> dets = pp.process(sample);
```

改为：

```cpp
    int sampleErrors = 0;
    std::vector<Detection> dets = pp.process(sample, sampleErrors);
    if (sampleErrors != 0) {
        throw std::runtime_error("postProcessorSelfCheck expected 0 error frames, got " + std::to_string(sampleErrors));
    }
```

------

- [ ] Step 2 — 运行验证

```bash
$ cmake --build build -j$(nproc)
# 预期：构建通过

$ ./build/perfTest --metadata models/best.metadata.json --postOnly --confThreshold 0.25 --nmsIouThreshold 0.45 --maxDetections 300 --debug 2>&1 | grep -iE "postprocess self check passed|nms passed|clamp passed"
# 预期：postprocess self check passed（sampleErrors=0 校验通过）

$ ./build/perfTest \
  --video /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 \
  --engineDir engines --metadata models/best.metadata.json \
  --batchMin 1 --batchMax 1 --runs 1 --maxFrames 50 --warmupBatches 10 \
  --confThreshold 0.25 --nmsIouThreshold 0.45 --maxDetections 300 \
  --reportDir /tmp/fix5 --debug 2>&1 | grep -vE "TensorRT\]" | grep -iE "errorFrames=|run done|completed"
$ /home/Disk-6T/miniconda3/envs/AISentinel/bin/python -c "import csv; r=list(csv.DictReader(open('/tmp/fix5/metrics.csv')))[0]; print('errorFrameCount', r['errorFrameCount'])"
# 预期：正常视频 errorFrameCount=0；短跑完成
```

✅ **完成的标志：** 构建通过；postOnly 自检通过（sampleErrors=0）；短跑 50 帧 errorFrameCount=0、无异常。

------

### Task 6: exportOnnx imgsz 鲁棒性与 CMake rpath 变量化

**目标：** `exportOnnx.py` 的 imgsz 取值增加多来源回退（Low11）；`CMakeLists.txt` rpath 用已有变量而非硬编码绝对路径（Low12）。

**涉及的文件：**

- `scripts/exportOnnx.py` — imgsz 取值鲁棒性。
- `CMakeLists.txt` — rpath 变量化。

------

- [ ] Step 1 — 实现

1. `scripts/exportOnnx.py` 文件头 Version 1.0 → 1.1，Description 追加“imgsz 取值多来源回退”。在 `normalizeImgsz` 后新增 dict/属性通用读取辅助函数：

```python
def readModelArg(source, key):
    if source is None:
        return None
    if isinstance(source, dict):
        return source.get(key)
    return getattr(source, key, None)
```

将 `validateModelFacts` 中 imgsz 取值段改为多来源回退（overrides → ckpt train_args → 模型 args），并打印来源；每个来源同时支持 dict 与属性对象，适配 Ultralytics 结构变化：

```python
    overrides = getattr(model, 'overrides', None) or {}
    modelImgsz = readModelArg(overrides, 'imgsz')
    imgszSource = 'overrides'
    if modelImgsz is None:
        ckpt = getattr(model, 'ckpt', None)
        trainArgs = readModelArg(ckpt, 'train_args')
        modelImgsz = readModelArg(trainArgs, 'imgsz')
        if modelImgsz is not None:
            imgszSource = 'ckpt.train_args'
    if modelImgsz is None:
        modelArgs = getattr(model, 'args', None)
        modelImgsz = readModelArg(modelArgs, 'imgsz')
        if modelImgsz is not None:
            imgszSource = 'model.args'
    if modelImgsz is None:
        fail('model imgsz not found in overrides/ckpt.train_args/model.args')
    modelImgszList = normalizeImgsz(modelImgsz)
    if any(v != EXPECTED_IMGSIZE for v in modelImgszList):
        fail(f'model imgsz mismatch: got {modelImgszList}, expected {EXPECTED_IMGSIZE}')

    debug(f'imgsz source={imgszSource} value={modelImgszList}', debugEnabled)
```

2. `CMakeLists.txt` 版本号（CMake 文件头 Version 1.0 → 1.1），Description 追加“rpath 用变量而非硬编码绝对路径”。把 rpath 段改为使用已有变量 `${CUDA_TOOLKIT_ROOT_DIR}/lib64`、`/usr/local/ffmpeg7/lib`、`${TENSORRT_LIB_DIR}`（FFmpeg 路径无独立变量，保留常量但加注释）：

```cmake
# ---- rpath：保证 build 树可执行文件运行时找到 CUDA 12.6 cudart、FFmpeg 与 TensorRT。
#         CUDA 与 TensorRT 路径用变量驱动，便于换机器时通过 -D 覆盖；FFmpeg 路径无独立变量，保留常量。----
set(CUDA_LIB_DIR ${CUDA_TOOLKIT_ROOT_DIR}/lib64)
set(CMAKE_BUILD_RPATH "${CUDA_LIB_DIR};/usr/local/ffmpeg7/lib;${TENSORRT_LIB_DIR}")
set(CMAKE_INSTALL_RPATH "${CUDA_LIB_DIR};/usr/local/ffmpeg7/lib;${TENSORRT_LIB_DIR}")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
```

------

- [ ] Step 2 — 运行验证

```bash
$ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTensorRT_ROOT=/home/Disk-6T/tensorrt -DOpenCV_DIR=/home/Disk-6T/opencv/build -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.6 >/dev/null && cmake --build build -j$(nproc) 2>&1 | grep -iE "error|Built" | tail -3
# 预期：配置+构建通过

$ /home/Disk-6T/miniconda3/envs/AISentinel/bin/python scripts/exportOnnx.py \
  --model models/best.pt --output models/best.onnx --metadata models/best.metadata.json \
  --imgSize 640 --debug 2>&1 | grep -iE "imgsz source|succeeded|metadata"
# 预期：输出 imgsz source=overrides value=...（每个值均为 640，例如 [640] 或 [640, 640]），导出成功（复用已有 onnx，metadata 字段不变）

$ ./build/perfTest --metadata models/best.metadata.json --selfCheck 2>&1 | grep -iE "Self check passed"
# 预期：metadata 校验通过（SHA256/字段未变）
```

✅ **完成的标志：** CMake 配置+构建通过；exportOnnx 输出 `imgsz source=overrides value=...`（每个值均为 640）且导出成功；perfTest selfCheck 仍通过。

------

### Task 7: 完整重跑验证刷新报告

**目标：** 应用全部修复后，重跑完整 batch 1-8 × 3 次正式验证，确认 24 行有效数据、fps 为纯流水线口径、报告各章节与结论正确。

**涉及的文件：**

- 无源码改动；仅运行验证与刷新 `reports/`。

------

- [ ] Step 1 — 执行完整重跑

```bash
$ rm -rf reports && ./build/perfTest \
  --video /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 \
  --engineDir engines --metadata models/best.metadata.json \
  --batchMin 1 --batchMax 8 --runs 3 --maxFrames 0 --warmupBatches 10 \
  --confThreshold 0.25 --nmsIouThreshold 0.45 --maxDetections 300 \
  --reportDir reports
# 预期：完整运行结束（约 30-40 分钟，占用 GPU），输出 Performance test completed: 24 run(s)
```

- [ ] Step 2 — 校验报告

```bash
$ /home/Disk-6T/miniconda3/envs/AISentinel/bin/python - <<'PY'
import csv
rows = list(csv.DictReader(open('reports/metrics.csv')))
print(len(rows))
print(sorted({int(r['batchSize']) for r in rows}))
print(all(float(r['fps']) > 0 for r in rows))
print(all(int(r['frameCount']) > 0 for r in rows))
print(all(int(r['errorFrameCount']) == 0 for r in rows))
PY
# 预期：第一行 24；第二行 [1, 2, 3, 4, 5, 6, 7, 8]；第三行 True；第四行 True；第五行 True

$ grep -E "^## " reports/performanceReport.md
# 预期：7 个章节齐全
$ sed -n '/## 结论/,$p' reports/performanceReport.md
# 预期：结论含最高 avg fps batch / 最低 avg latency batch / GPU util 最高 batch / 阶段耗时不可相加说明
```

✅ **完成的标志：** 完整重跑无异常退出；CSV 24 行、batchSize 1-8、所有 fps>0、frameCount>0、errorFrameCount=0；Markdown 7 章节齐全、结论正确。修复后的 fps 为纯流水线口径（不含 init/warmup）。

---

## 自我复审结果

### 规范覆盖（代码审查正文 12 个问题）

- High1 endToEndMs 计时：Task 1。
- High2 realFrameCount 死代码/隐式推断：Task 1（显式传递 + 删去重）。
- High3 pendingException 非原子读：Task 1（atomic<bool>）。
- Medium4 设计耦合注释：Task 1（runOnce 注释）。
- Medium5 errorFrameCount 未实现：Task 5（NaN/Inf 帧统计）。
- Medium6 inferRunner 误导注释：Task 2。
- Medium7 GpuMonitor 采样不精确：Task 3（cv wait_until）。
- Medium8 sanityDetections 语义：Task 1（注释 + 来源日志）。
- Low9 reportWriter 重复遍历：Task 4（BatchSummary 合并）。
- Low10 日志小数截断：Task 1（fmtMs）+ Task 2（warmup）。
- Low11 exportOnnx imgsz 鲁棒性：Task 6。
- Low12 CMake rpath 变量化：Task 6。

注：原审查报告总览写“3 High + 6 Medium + 4 Low”，但正文实际列出 3 High + 5 Medium + 4 Low；本计划覆盖正文全部 12 项。

### 类型一致性

- `PostProcessor::process` 新签名 `(const BatchResult&, int&)` 在 Task 5 同时更新 header、impl、perfPipeline 调用、perfTestMain 自检调用，四处一致。
- `RunState.hasException`（atomic<bool>）与三处线程循环读取一致；`pendingException`（exception_ptr）仍由 `exceptionMutex` 保护，`runOnce` rethrow 路径不变。
- `BatchResult::realFrameCount` 由 inferThread 显式写入（满 batch=batchSize、尾 batch=补齐前数量），postProcessor 与 postProcessThread 直接信任，不再有去重推断路径。
- `fmtMs` 在 perfPipeline 与 inferRunner 各自定义，且均放在首次使用前（独立编译单元，不跨文件依赖）。
- `BatchSummary` 为 reportWriter 内局部结构，不影响外部接口。
- `GpuMonitor` 新增 `cvMutex_`/`cv_` 成员在 header 与 cpp 一致；`stop` 的 notify 与 `sampleLoop` 的 `wait_until` 配对；采样失败不写入旧样本/脏样本。

### 验证完整性

- 每个任务都有构建命令与运行命令。
- 每个任务都有明确关键输出预期与 ✅ 完成标志。
- Task 1 用 batch8 的 100 帧短跑同时验证计时口径（endToEndMs 不含 init/warmup）与尾 batch `realFrameCount=4`。
- Task 5 用 50 帧短跑验证 errorFrameCount=0。
- Task 7 用完整 batch 1-8 × 3 验证最终报告刷新。
- 全程不使用测试框架、不安排 Git 操作。

### 占位符扫描

- 无 TODO / TBD / “稍后实现”；每个步骤代码块完整给出改动段落。
- 完整文件仅 Python/CMake 改动段落给出上下文锚点（如 imgsz 段、rpath 段），其余保持不变。
