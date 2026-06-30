# RTX 3090 YOLOv8 TensorRT INT8 Batch Performance Report

## 测试环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3090 |
| Driver | 580.142 |
| CUDA Runtime | 12.6 |
| TensorRT | 10.7.0 |
| FFmpeg | 7.1.1 |
| OpenCV | 4.14.0-pre |

## 模型与数据

| 项目 | 值 |
|---|---|
| 模型路径 | models/best.pt |
| ONNX 路径 | models/best.onnx |
| 模型 SHA256 | bc686d5ef4528553f8ae8dd10b53e89cb56f6bdbddd02bd1c1b61325a93ad4c3 |
| 输入尺寸 | 640x640 |
| 输入布局 | NCHW_RGB_FLOAT32_0_1 |
| 输出 | output0 [B,7,8400] |
| 类别名 | fullBody, head, upperBody |
| 测试视频 | /home/Disk-6T/AI_Sentinel_data/old_gold_recycling_data/AI_Sentinel_Video_Standard_Library/customer_service/3810_125502.mp4 |
| 标定目录 | /home/Disk-6T/Datasets/person_head_upbody_int8_images |
| Engine 数量 | 8 |

## 测试方法

- batch 范围: 1-8
- 每个 batch 正式 run 次数: 3
- maxFrames: 0 (0 表示完整视频)
- warmupBatches: 10
- 后处理阈值: confThreshold=0.25, nmsIouThreshold=0.45, maxDetections=300
- 运行时: 1 解码线程 + 1 推理线程 + 1 后处理线程 + 1 NVML 采样线程
- 计时边界: 阶段累计耗时用于瓶颈定位，不可直接相加为 endToEndMs；fps 与 endToEndMs 用于整体吞吐判断

## 总览表

> 口径说明：`avg fps` 是完整视频流水线 end-to-end FPS；`avg TRT-only inferMs/batch` 是 TensorRT `context->enqueueV3` 周围的 CUDA event 时间，不包含解码、预处理、D2H、CPU 后处理、队列等待或 CPU 调度。

| batch | runs | avg fps | min fps | max fps | avg endToEndMs | avg TRT-only inferMs/batch | avg GPU util | max memUsedMb |
|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 922.152002 | 917.475868 | 926.773485 | 48800.807790 | 0.786787 | 75.220981 | 1144.437500 |
| 2 | 3 | 886.169404 | 864.469728 | 908.137242 | 50802.043607 | 1.091445 | 50.870633 | 1150.437500 |
| 3 | 3 | 866.884568 | 832.650782 | 931.480866 | 52050.688384 | 1.273599 | 40.446714 | 1170.437500 |
| 4 | 3 | 823.609845 | 817.393582 | 832.351399 | 54641.982228 | 1.770464 | 36.910716 | 1164.437500 |
| 5 | 3 | 818.701306 | 817.483320 | 821.137156 | 54966.565392 | 2.058692 | 34.314860 | 1188.437500 |
| 6 | 3 | 817.399979 | 810.010549 | 824.817002 | 55056.841443 | 2.307812 | 32.321960 | 1206.437500 |
| 7 | 3 | 802.701915 | 799.175266 | 806.263439 | 56062.635496 | 2.680948 | 31.798990 | 1224.437500 |
| 8 | 3 | 811.189671 | 806.378000 | 813.693152 | 55476.291242 | 2.798508 | 30.906347 | 1254.437500 |

## 分 batch 详细结果

> 详细结果中的 `avgInferenceMsPerBatch` 与总览表中的 `avg TRT-only inferMs/batch` 是同一口径：TensorRT `context->enqueueV3` 周围的 CUDA event 时间，非完整 pipeline 单帧耗时。

### batch 1 run 0

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 45001 |
| initMs | 35.719021 |
| warmupMs | 71.133557 |
| endToEndMs | 48556.633000 |
| fps | 926.773485 |
| avgLatencyMsPerFrame | 1.079012 |
| avgInferenceMsPerBatch | 0.780898 |
| decodeMs | 48431.359060 |
| preprocessMs | 632.624673 |
| inferenceMs | 35141.178909 |
| outputCopyMs | 703.458558 |
| postprocessMs | 48556.318624 |
| avgGpuUtil | 73.655738 |
| maxGpuUtil | 81.000000 |
| avgMemUsedMb | 1137.116291 |
| maxMemUsedMb | 1144.437500 |
| avgPowerW | 259.908664 |
| maxPowerW | 275.727000 |
| avgTempC | 70.204918 |
| maxTempC | 74.000000 |
| detectionCount | 417467 |
| errorFrameCount | 0 |

### batch 1 run 1

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 45001 |
| initMs | 17.200029 |
| warmupMs | 7.787499 |
| endToEndMs | 48797.088860 |
| fps | 922.206653 |
| avgLatencyMsPerFrame | 1.084356 |
| avgInferenceMsPerBatch | 0.790203 |
| decodeMs | 48557.961041 |
| preprocessMs | 640.926017 |
| inferenceMs | 35559.927933 |
| outputCopyMs | 707.913757 |
| postprocessMs | 48796.854863 |
| avgGpuUtil | 75.889796 |
| maxGpuUtil | 81.000000 |
| avgMemUsedMb | 1135.848214 |
| maxMemUsedMb | 1144.437500 |
| avgPowerW | 275.234078 |
| maxPowerW | 281.503000 |
| avgTempC | 75.881633 |
| maxTempC | 78.000000 |
| detectionCount | 417467 |
| errorFrameCount | 0 |

### batch 1 run 2

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 45001 |
| initMs | 16.656539 |
| warmupMs | 7.802210 |
| endToEndMs | 49048.701511 |
| fps | 917.475868 |
| avgLatencyMsPerFrame | 1.089947 |
| avgInferenceMsPerBatch | 0.789260 |
| decodeMs | 48830.015107 |
| preprocessMs | 645.005089 |
| inferenceMs | 35517.471279 |
| outputCopyMs | 713.367037 |
| postprocessMs | 49048.525381 |
| avgGpuUtil | 76.117409 |
| maxGpuUtil | 80.000000 |
| avgMemUsedMb | 1136.743674 |
| maxMemUsedMb | 1144.437500 |
| avgPowerW | 278.279453 |
| maxPowerW | 282.688000 |
| avgTempC | 78.161943 |
| maxTempC | 79.000000 |
| detectionCount | 417467 |
| errorFrameCount | 0 |

### batch 2 run 0

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 22501 |
| initMs | 24.357012 |
| warmupMs | 10.825008 |
| endToEndMs | 49553.082862 |
| fps | 908.137242 |
| avgLatencyMsPerFrame | 1.101155 |
| avgInferenceMsPerBatch | 1.065343 |
| decodeMs | 49364.654015 |
| preprocessMs | 676.233888 |
| inferenceMs | 23971.293323 |
| outputCopyMs | 629.434625 |
| postprocessMs | 49552.774019 |
| avgGpuUtil | 53.321285 |
| maxGpuUtil | 78.000000 |
| avgMemUsedMb | 1135.913906 |
| maxMemUsedMb | 1144.437500 |
| avgPowerW | 267.262651 |
| maxPowerW | 282.101000 |
| avgTempC | 77.413655 |
| maxTempC | 79.000000 |
| detectionCount | 417337 |
| errorFrameCount | 0 |

### batch 2 run 1

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 22501 |
| initMs | 19.340326 |
| warmupMs | 10.470608 |
| endToEndMs | 50796.858432 |
| fps | 885.901242 |
| avgLatencyMsPerFrame | 1.128794 |
| avgInferenceMsPerBatch | 1.080127 |
| decodeMs | 50617.545998 |
| preprocessMs | 690.512000 |
| inferenceMs | 24303.937286 |
| outputCopyMs | 679.134400 |
| postprocessMs | 50796.597345 |
| avgGpuUtil | 50.305882 |
| maxGpuUtil | 56.000000 |
| avgMemUsedMb | 1134.585049 |
| maxMemUsedMb | 1150.437500 |
| avgPowerW | 264.520525 |
| maxPowerW | 271.281000 |
| avgTempC | 77.066667 |
| maxTempC | 78.000000 |
| detectionCount | 417337 |
| errorFrameCount | 0 |

### batch 2 run 2

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 22501 |
| initMs | 16.909126 |
| warmupMs | 10.218004 |
| endToEndMs | 52056.189526 |
| fps | 864.469728 |
| avgLatencyMsPerFrame | 1.156779 |
| avgInferenceMsPerBatch | 1.128865 |
| decodeMs | 51977.577474 |
| preprocessMs | 720.410176 |
| inferenceMs | 25400.596598 |
| outputCopyMs | 686.980928 |
| postprocessMs | 52055.973400 |
| avgGpuUtil | 48.984733 |
| maxGpuUtil | 56.000000 |
| avgMemUsedMb | 1138.604008 |
| maxMemUsedMb | 1150.437500 |
| avgPowerW | 262.155611 |
| maxPowerW | 269.933000 |
| avgTempC | 76.973282 |
| maxTempC | 78.000000 |
| detectionCount | 417337 |
| errorFrameCount | 0 |

### batch 3 run 0

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 15001 |
| initMs | 31.886752 |
| warmupMs | 12.293907 |
| endToEndMs | 48311.244641 |
| fps | 931.480866 |
| avgLatencyMsPerFrame | 1.073559 |
| avgInferenceMsPerBatch | 1.241767 |
| decodeMs | 48244.729867 |
| preprocessMs | 635.213729 |
| inferenceMs | 18627.751777 |
| outputCopyMs | 531.545119 |
| postprocessMs | 48311.103992 |
| avgGpuUtil | 43.148148 |
| maxGpuUtil | 46.000000 |
| avgMemUsedMb | 1168.271348 |
| maxMemUsedMb | 1170.437500 |
| avgPowerW | 264.423790 |
| maxPowerW | 269.110000 |
| avgTempC | 76.979424 |
| maxTempC | 78.000000 |
| detectionCount | 417375 |
| errorFrameCount | 0 |

### batch 3 run 1

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 15001 |
| initMs | 16.602747 |
| warmupMs | 11.969335 |
| endToEndMs | 53795.353954 |
| fps | 836.522054 |
| avgLatencyMsPerFrame | 1.195426 |
| avgInferenceMsPerBatch | 1.290613 |
| decodeMs | 53540.065005 |
| preprocessMs | 683.895969 |
| inferenceMs | 19360.491123 |
| outputCopyMs | 730.220320 |
| postprocessMs | 53795.044830 |
| avgGpuUtil | 39.611111 |
| maxGpuUtil | 46.000000 |
| avgMemUsedMb | 1149.043519 |
| maxMemUsedMb | 1152.437500 |
| avgPowerW | 254.101152 |
| maxPowerW | 268.009000 |
| avgTempC | 76.248148 |
| maxTempC | 78.000000 |
| detectionCount | 417375 |
| errorFrameCount | 0 |

### batch 3 run 2

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 15001 |
| initMs | 16.725866 |
| warmupMs | 11.895185 |
| endToEndMs | 54045.466557 |
| fps | 832.650782 |
| avgLatencyMsPerFrame | 1.200984 |
| avgInferenceMsPerBatch | 1.288415 |
| decodeMs | 53820.157885 |
| preprocessMs | 681.479936 |
| inferenceMs | 19327.511858 |
| outputCopyMs | 749.384224 |
| postprocessMs | 54045.272674 |
| avgGpuUtil | 38.580882 |
| maxGpuUtil | 43.000000 |
| avgMemUsedMb | 1151.097886 |
| maxMemUsedMb | 1152.437500 |
| avgPowerW | 252.308930 |
| maxPowerW | 259.342000 |
| avgTempC | 75.702206 |
| maxTempC | 76.000000 |
| detectionCount | 417375 |
| errorFrameCount | 0 |

### batch 4 run 0

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 11251 |
| initMs | 21.408545 |
| warmupMs | 15.024833 |
| endToEndMs | 54064.905848 |
| fps | 832.351399 |
| avgLatencyMsPerFrame | 1.201416 |
| avgInferenceMsPerBatch | 1.777177 |
| decodeMs | 53896.958790 |
| preprocessMs | 689.020864 |
| inferenceMs | 19995.021243 |
| outputCopyMs | 816.520608 |
| postprocessMs | 54064.608531 |
| avgGpuUtil | 36.955882 |
| maxGpuUtil | 39.000000 |
| avgMemUsedMb | 1163.318474 |
| maxMemUsedMb | 1164.437500 |
| avgPowerW | 252.202544 |
| maxPowerW | 255.724000 |
| avgTempC | 75.176471 |
| maxTempC | 76.000000 |
| detectionCount | 417859 |
| errorFrameCount | 0 |

### batch 4 run 1

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 11251 |
| initMs | 17.637422 |
| warmupMs | 15.078127 |
| endToEndMs | 55054.261510 |
| fps | 817.393582 |
| avgLatencyMsPerFrame | 1.223401 |
| avgInferenceMsPerBatch | 1.773484 |
| decodeMs | 54903.762687 |
| preprocessMs | 684.834688 |
| inferenceMs | 19953.464541 |
| outputCopyMs | 797.716160 |
| postprocessMs | 55053.910186 |
| avgGpuUtil | 36.750903 |
| maxGpuUtil | 39.000000 |
| avgMemUsedMb | 1163.317013 |
| maxMemUsedMb | 1164.437500 |
| avgPowerW | 250.706477 |
| maxPowerW | 256.619000 |
| avgTempC | 74.992780 |
| maxTempC | 76.000000 |
| detectionCount | 417859 |
| errorFrameCount | 0 |

### batch 4 run 2

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 11251 |
| initMs | 19.875182 |
| warmupMs | 15.092095 |
| endToEndMs | 54806.779326 |
| fps | 821.084555 |
| avgLatencyMsPerFrame | 1.217901 |
| avgInferenceMsPerBatch | 1.760730 |
| decodeMs | 54603.869834 |
| preprocessMs | 683.026688 |
| inferenceMs | 19809.973975 |
| outputCopyMs | 795.872192 |
| postprocessMs | 54806.404535 |
| avgGpuUtil | 37.025362 |
| maxGpuUtil | 41.000000 |
| avgMemUsedMb | 1163.334239 |
| maxMemUsedMb | 1164.437500 |
| avgPowerW | 251.248192 |
| maxPowerW | 256.116000 |
| avgTempC | 75.003623 |
| maxTempC | 76.000000 |
| detectionCount | 417859 |
| errorFrameCount | 0 |

### batch 5 run 0

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 9001 |
| initMs | 17.056231 |
| warmupMs | 17.618528 |
| endToEndMs | 55048.209679 |
| fps | 817.483443 |
| avgLatencyMsPerFrame | 1.223266 |
| avgInferenceMsPerBatch | 2.046326 |
| decodeMs | 54901.943570 |
| preprocessMs | 668.147840 |
| inferenceMs | 18418.980741 |
| outputCopyMs | 846.550880 |
| postprocessMs | 55047.739352 |
| avgGpuUtil | 34.036101 |
| maxGpuUtil | 38.000000 |
| avgMemUsedMb | 1186.992103 |
| maxMemUsedMb | 1188.437500 |
| avgPowerW | 248.705921 |
| maxPowerW | 253.255000 |
| avgTempC | 74.823105 |
| maxTempC | 75.000000 |
| detectionCount | 417825 |
| errorFrameCount | 0 |

### batch 5 run 1

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 9001 |
| initMs | 16.969422 |
| warmupMs | 17.589505 |
| endToEndMs | 55048.218013 |
| fps | 817.483320 |
| avgLatencyMsPerFrame | 1.223267 |
| avgInferenceMsPerBatch | 2.058121 |
| decodeMs | 54826.412594 |
| preprocessMs | 670.637824 |
| inferenceMs | 18525.144428 |
| outputCopyMs | 845.559872 |
| postprocessMs | 55048.018559 |
| avgGpuUtil | 34.259928 |
| maxGpuUtil | 38.000000 |
| avgMemUsedMb | 1186.125677 |
| maxMemUsedMb | 1188.437500 |
| avgPowerW | 248.693422 |
| maxPowerW | 252.375000 |
| avgTempC | 74.754513 |
| maxTempC | 75.000000 |
| detectionCount | 417825 |
| errorFrameCount | 0 |

### batch 5 run 2

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 9001 |
| initMs | 27.465885 |
| warmupMs | 17.616226 |
| endToEndMs | 54803.268485 |
| fps | 821.137156 |
| avgLatencyMsPerFrame | 1.217823 |
| avgInferenceMsPerBatch | 2.071628 |
| decodeMs | 54761.296521 |
| preprocessMs | 678.562272 |
| inferenceMs | 18646.722132 |
| outputCopyMs | 848.551808 |
| postprocessMs | 54803.005662 |
| avgGpuUtil | 34.648551 |
| maxGpuUtil | 38.000000 |
| avgMemUsedMb | 1181.109375 |
| maxMemUsedMb | 1182.437500 |
| avgPowerW | 248.485598 |
| maxPowerW | 252.885000 |
| avgTempC | 74.778986 |
| maxTempC | 75.000000 |
| detectionCount | 417825 |
| errorFrameCount | 0 |

### batch 6 run 0

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 7501 |
| initMs | 28.688515 |
| warmupMs | 22.744893 |
| endToEndMs | 55556.066565 |
| fps | 810.010549 |
| avgLatencyMsPerFrame | 1.234552 |
| avgInferenceMsPerBatch | 2.313005 |
| decodeMs | 55469.055474 |
| preprocessMs | 661.152928 |
| inferenceMs | 17349.848169 |
| outputCopyMs | 795.841952 |
| postprocessMs | 55555.732373 |
| avgGpuUtil | 31.838710 |
| maxGpuUtil | 37.000000 |
| avgMemUsedMb | 1205.368056 |
| maxMemUsedMb | 1206.437500 |
| avgPowerW | 246.153118 |
| maxPowerW | 249.105000 |
| avgTempC | 74.179211 |
| maxTempC | 75.000000 |
| detectionCount | 417825 |
| errorFrameCount | 0 |

### batch 6 run 1

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 7501 |
| initMs | 30.329605 |
| warmupMs | 19.563764 |
| endToEndMs | 54558.768688 |
| fps | 824.817002 |
| avgLatencyMsPerFrame | 1.212390 |
| avgInferenceMsPerBatch | 2.321014 |
| decodeMs | 54469.457418 |
| preprocessMs | 664.588064 |
| inferenceMs | 17409.925436 |
| outputCopyMs | 811.562848 |
| postprocessMs | 54558.477637 |
| avgGpuUtil | 32.408759 |
| maxGpuUtil | 36.000000 |
| avgMemUsedMb | 1205.063869 |
| maxMemUsedMb | 1206.437500 |
| avgPowerW | 248.010164 |
| maxPowerW | 250.830000 |
| avgTempC | 74.565693 |
| maxTempC | 75.000000 |
| detectionCount | 417826 |
| errorFrameCount | 0 |

### batch 6 run 2

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 7501 |
| initMs | 17.849203 |
| warmupMs | 19.643501 |
| endToEndMs | 55055.689076 |
| fps | 817.372387 |
| avgLatencyMsPerFrame | 1.223433 |
| avgInferenceMsPerBatch | 2.289418 |
| decodeMs | 55013.637790 |
| preprocessMs | 662.723648 |
| inferenceMs | 17172.923122 |
| outputCopyMs | 793.815712 |
| postprocessMs | 55055.380483 |
| avgGpuUtil | 32.718412 |
| maxGpuUtil | 37.000000 |
| avgMemUsedMb | 1204.862139 |
| maxMemUsedMb | 1206.437500 |
| avgPowerW | 246.767094 |
| maxPowerW | 258.776000 |
| avgTempC | 74.209386 |
| maxTempC | 75.000000 |
| detectionCount | 417826 |
| errorFrameCount | 0 |

### batch 7 run 0

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 6429 |
| initMs | 18.892561 |
| warmupMs | 22.863542 |
| endToEndMs | 55814.263444 |
| fps | 806.263439 |
| avgLatencyMsPerFrame | 1.240289 |
| avgInferenceMsPerBatch | 2.682061 |
| decodeMs | 55732.680056 |
| preprocessMs | 656.483136 |
| inferenceMs | 17242.972886 |
| outputCopyMs | 784.155904 |
| postprocessMs | 55813.961367 |
| avgGpuUtil | 31.790036 |
| maxGpuUtil | 36.000000 |
| avgMemUsedMb | 1223.119440 |
| maxMemUsedMb | 1224.437500 |
| avgPowerW | 249.031840 |
| maxPowerW | 258.776000 |
| avgTempC | 74.772242 |
| maxTempC | 75.000000 |
| detectionCount | 418154 |
| errorFrameCount | 0 |

### batch 7 run 1

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 6429 |
| initMs | 21.097419 |
| warmupMs | 22.833228 |
| endToEndMs | 56309.300259 |
| fps | 799.175266 |
| avgLatencyMsPerFrame | 1.251290 |
| avgInferenceMsPerBatch | 2.677038 |
| decodeMs | 56139.573683 |
| preprocessMs | 655.035552 |
| inferenceMs | 17210.680295 |
| outputCopyMs | 786.571136 |
| postprocessMs | 56308.837149 |
| avgGpuUtil | 31.844523 |
| maxGpuUtil | 36.000000 |
| avgMemUsedMb | 1223.001546 |
| maxMemUsedMb | 1224.437500 |
| avgPowerW | 248.228922 |
| maxPowerW | 252.020000 |
| avgTempC | 74.611307 |
| maxTempC | 75.000000 |
| detectionCount | 418154 |
| errorFrameCount | 0 |

### batch 7 run 2

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 6429 |
| initMs | 17.194837 |
| warmupMs | 22.995083 |
| endToEndMs | 56064.342786 |
| fps | 802.667039 |
| avgLatencyMsPerFrame | 1.245847 |
| avgInferenceMsPerBatch | 2.683744 |
| decodeMs | 55936.664788 |
| preprocessMs | 653.496992 |
| inferenceMs | 17253.790068 |
| outputCopyMs | 789.281664 |
| postprocessMs | 56064.079037 |
| avgGpuUtil | 31.762411 |
| maxGpuUtil | 36.000000 |
| avgMemUsedMb | 1223.166667 |
| maxMemUsedMb | 1224.437500 |
| avgPowerW | 248.386298 |
| maxPowerW | 253.208000 |
| avgTempC | 74.734043 |
| maxTempC | 75.000000 |
| detectionCount | 418154 |
| errorFrameCount | 0 |

### batch 8 run 0

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 5626 |
| initMs | 26.384899 |
| warmupMs | 25.158897 |
| endToEndMs | 55304.631625 |
| fps | 813.693152 |
| avgLatencyMsPerFrame | 1.228965 |
| avgInferenceMsPerBatch | 2.793287 |
| decodeMs | 55187.422322 |
| preprocessMs | 639.917568 |
| inferenceMs | 15715.032817 |
| outputCopyMs | 750.349120 |
| postprocessMs | 55304.106802 |
| avgGpuUtil | 31.115108 |
| maxGpuUtil | 34.000000 |
| avgMemUsedMb | 1241.299460 |
| maxMemUsedMb | 1254.437500 |
| avgPowerW | 248.008018 |
| maxPowerW | 254.793000 |
| avgTempC | 74.665468 |
| maxTempC | 75.000000 |
| detectionCount | 418143 |
| errorFrameCount | 0 |

### batch 8 run 1

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 5626 |
| initMs | 32.054877 |
| warmupMs | 25.173410 |
| endToEndMs | 55806.334022 |
| fps | 806.378000 |
| avgLatencyMsPerFrame | 1.240113 |
| avgInferenceMsPerBatch | 2.806326 |
| decodeMs | 55541.836851 |
| preprocessMs | 637.940960 |
| inferenceMs | 15788.388023 |
| outputCopyMs | 758.203744 |
| postprocessMs | 55805.890431 |
| avgGpuUtil | 31.035587 |
| maxGpuUtil | 34.000000 |
| avgMemUsedMb | 1246.663256 |
| maxMemUsedMb | 1248.437500 |
| avgPowerW | 247.693391 |
| maxPowerW | 255.089000 |
| avgTempC | 74.768683 |
| maxTempC | 75.000000 |
| detectionCount | 418143 |
| errorFrameCount | 0 |

### batch 8 run 2

| 指标 | 值 |
|---|---|
| frameCount | 45001 |
| batchCount | 5626 |
| initMs | 21.741606 |
| warmupMs | 24.995636 |
| endToEndMs | 55317.908079 |
| fps | 813.497863 |
| avgLatencyMsPerFrame | 1.229260 |
| avgInferenceMsPerBatch | 2.795913 |
| decodeMs | 55279.417205 |
| preprocessMs | 638.863136 |
| inferenceMs | 15729.805153 |
| outputCopyMs | 746.625471 |
| postprocessMs | 55317.382181 |
| avgGpuUtil | 30.568345 |
| maxGpuUtil | 33.000000 |
| avgMemUsedMb | 1241.213129 |
| maxMemUsedMb | 1242.437500 |
| avgPowerW | 246.672388 |
| maxPowerW | 253.166000 |
| avgTempC | 74.733813 |
| maxTempC | 75.000000 |
| detectionCount | 418143 |
| errorFrameCount | 0 |

## 检测结果 sanity check

前 10 个检测（frameId, classId, confidence, x1, y1, x2, y2）：

| frameId | classId | confidence | x1 | y1 | x2 | y2 |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.835567 | 1355.680664 | 711.644897 | 1560.084473 | 1121.682495 |
| 0 | 1 | 0.818884 | 1364.523926 | 716.104004 | 1445.392090 | 812.552734 |
| 0 | 1 | 0.812273 | 1107.415283 | 353.182251 | 1175.279053 | 434.013306 |
| 0 | 2 | 0.803547 | 1057.711426 | 353.026001 | 1242.007324 | 590.678833 |
| 0 | 2 | 0.793111 | 1354.197998 | 713.091064 | 1542.730957 | 989.250244 |
| 0 | 2 | 0.306055 | 149.119141 | 187.575256 | 206.411072 | 278.099915 |
| 0 | 1 | 0.305610 | 153.538666 | 189.604004 | 181.372772 | 218.938477 |
| 0 | 1 | 0.273321 | 2007.981445 | 120.931458 | 2034.084473 | 149.813293 |
| 1 | 1 | 0.845091 | 1111.372803 | 353.793884 | 1178.892334 | 432.503113 |
| 1 | 1 | 0.818090 | 1364.601074 | 716.173462 | 1445.408203 | 813.094604 |

## Batch FPS 口径与瓶颈分析

### 关键判断

本报告总览表中的 `avg fps` 是完整视频流水线吞吐，即解码 → GPU 预处理 → TensorRT → D2H → CPU 后处理的 end-to-end FPS，不能直接解读为纯 TensorRT 推理 FPS。

`avg TRT-only inferMs/batch` 的计算口径是：累计 `inferenceMs / batchCount`。这里的 `inferenceMs` 来自 TensorRT `context->enqueueV3` 周围的 CUDA event 计时，只覆盖模型在 GPU 上的推理执行，不包含解码、CUDA 预处理、D2H、host 输出复制、CPU 后处理、NMS、队列等待或 CPU 调度。

从 `inferenceMs` 反推可见，batch 增大后纯 TensorRT 推理的每帧摊销成本整体下降，纯推理吞吐反而上升；下降的是单路视频完整流水线 FPS。

| batch | pipeline fps | pipeline ms/frame | TRT-only ms/batch | TRT-only ms/frame | 纯推理等效 fps | avg GPU util |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 922.152002 | 1.084438 | 0.786787 | 0.786787 | 1271.0 | 75.220981% |
| 2 | 886.169404 | 1.128909 | 1.091445 | 0.545722 | 1832.4 | 50.870633% |
| 3 | 866.884568 | 1.156656 | 1.273599 | 0.424533 | 2355.4 | 40.446714% |
| 4 | 823.609845 | 1.214239 | 1.770464 | 0.442616 | 2259.1 | 36.910716% |
| 5 | 818.701306 | 1.221452 | 2.058692 | 0.411738 | 2428.5 | 34.314860% |
| 6 | 817.399979 | 1.223458 | 2.307812 | 0.384635 | 2599.6 | 32.321960% |
| 7 | 802.701915 | 1.245809 | 2.680948 | 0.382993 | 2610.9 | 31.798990% |
| 8 | 811.189671 | 1.232779 | 2.798508 | 0.349813 | 2858.2 | 30.906347% |

计算示例：batch1 的 `TRT-only ms/frame = 0.786787 / 1 = 0.786787 ms`，但完整 pipeline 的吞吐节拍是 `1.084438 ms/frame`；batch8 的 `TRT-only ms/frame = 2.798508 / 8 = 0.349813 ms`，这是 8 帧 batch 的摊销模型推理成本，不是真实单帧端到端延迟。

### 为什么 batch 增大但 end-to-end FPS 下降

1. **TensorRT 不是当前瓶颈。** batch1 的累计 TensorRT inference 时间约 35.4s；batch8 只有约 15.7s。若瓶颈在 TensorRT，batch8 的整体耗时应明显下降，但实际 end-to-end 仍约 55.5s。
2. **GPU 利用率随 batch 增大下降。** batch1 平均 GPU util 约 75%，batch8 约 31%。这说明大 batch 时 GPU 更经常等待帧供给、host 后处理或同步，而不是持续满载计算。
3. **当前是单路视频输入。** 单路视频需要等够 batchSize 帧才能发起一次推理。batch 变大后，推理调用次数减少，但帧收集、host 输出搬运、CPU 后处理和队列同步的节奏更粗，未必能提升单路 end-to-end FPS。
4. **CPU/host 侧逐帧工作不会因 batch 消失。** YOLO 输出仍需逐帧扫描 anchors、做阈值判断、坐标还原和 NMS。即使检测结果很少，基础扫描成本仍存在。

### 现有阶段耗时的注意事项

`decodeMs` 和 `postprocessMs` 当前接近 `endToEndMs`，但它们在代码中是对应线程从启动到退出的墙钟时间，包含队列等待和下游/上游反压，不等同于真实 active decode 或 active postprocess 时间。

因此，当前报告可以确定：完整流水线瓶颈在非 TensorRT 侧；但如果要精确拆分解码 active、后处理 active、队列等待、D2H 后 host copy 等，需要增加更细粒度的计时字段。

建议后续补充指标：

- `inferMsPerFrame`
- `modelOnlyFps = frameCount / inferenceMs`
- `decodeActiveMs` / `decodeQueueWaitMs`
- `postActiveMs` / `postQueueWaitMs`
- `hostOutputAssignMs`
- `queuePushWaitMs` / `queuePopWaitMs`
- batch/result queue occupancy

## RTX 3090 解码上限实测

### 测试对象

当前测试视频编码参数：

| 项目 | 值 |
|---|---|
| codec | HEVC / H.265 Main |
| 分辨率 | 2560x1440 |
| 帧率 | 25 fps |
| pixel format | yuvj420p |
| 解码路径 | FFmpeg CUDA / NVDEC，`perfTest --decodeOnly` |

### 单路 decodeOnly 参考

| 测试 | 帧数 | 耗时 | 实测 FPS |
|---|---:|---:|---:|
| 单路完整视频 decodeOnly | 45001 | 52.623s | 855.2 |
| 单路 10000 帧 decodeOnly | 10000 | 12.081s | 827.7 |

单路 decodeOnly 不能完全打满 NVDEC，因为还包含 FFmpeg demux、host 调度、单进程提交节奏等开销。

### 多路并发 decodeOnly 压测

每路解码同一个视频的前 10000 帧，统计总帧数 / wall time。

| 并发路数 | 成功进程 | 总帧数 | wall time | aggregate decode FPS | 单路平均 FPS |
|---:|---:|---:|---:|---:|---:|
| 1 | 1/1 | 10000 | 12.081s | 827.7 | 827.7 |
| 2 | 2/2 | 20000 | 19.105s | 1046.8 | 523.4 |
| 4 | 4/4 | 40000 | 37.843s | 1057.0 | 264.2 |
| 8 | 8/8 | 80000 | 75.526s | 1059.2 | 132.4 |

4 路并发复测并采样 `nvidia-smi utilization.decoder`：

| 指标 | 值 |
|---|---:|
| aggregate decode FPS | 1058.4 |
| avg decoder util | 97.2% |
| max decoder util | 100.0% |
| avg GPU util | 11.3% |
| avg memory util | 5.8% |
| avg power | 157.4 W |

### 解码上限结论

在当前 HEVC 2560x1440 视频、FFmpeg CUDA/NVDEC 路径下，RTX 3090 的实测解码上限约为 **1050-1060 fps**。4 路并发时 decoder util 已接近 100%，8 路并发总吞吐不再提升，说明已经触达 NVDEC 解码侧上限。

换算成当前 25fps 视频流，理论约等于 **42 路实时 1440p25 HEVC 解码**（1050 / 25 ≈ 42）。实际工程中还要预留 demux、预处理、推理、后处理、显存带宽和调度余量，因此可用路数应低于这个理论换算值。

## 结论

- 最高 avg fps 的 batch: 1 (922.152002 fps)
- 最低 avg latency 的 batch: 1 (1.084438 ms/frame)
- GPU util 最高的 batch: 1 (75.220981%)
- 纯 TensorRT 推理吞吐随 batch 增大整体上升；batch8 纯推理等效吞吐约 2858 fps。
- 单路视频完整流水线 FPS 随 batch 增大下降，主要瓶颈不在 TensorRT，而在非推理侧：帧供给/NVDEC 解码、host 侧逐帧处理与流水线同步。
- 当前视频 HEVC 2560x1440@25fps 在 RTX 3090 上的 NVDEC 实测上限约 1050-1060 fps。
- 说明：阶段累计耗时（decode/preprocess/inference/outputCopy/postprocess）为并行流水线各阶段独立计时，不可直接相加为 endToEndMs；其中 decode/postprocess 现有字段还包含线程等待时间，不能直接视作 active 阶段耗时。
