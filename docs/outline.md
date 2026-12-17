# 纲要：Iridium-RVC-v2

> 只写当前已落地且仍成立的事实。

## 现状

- 工作区 `Iridium-RVC-v2/`（Rust edition 2024）已落地离线变声管线：三张模型图（ContentVec / RMVPE / Generator）由自有 ONNX wire 解析器读取 `.onnx` 权重，在自有图执行器上与 `CpuBackend`（AVX-512/AVX2/标量内核）和 `VulkanBackend`（原生 Vulkan compute，ash 0.38，SPIR-V 由 glslc 构建期编译）两种计算后端上执行。
- 离线转换质量已过 B1：`cpu` 全链 `max_abs_diff=0.009581`、`SNR=35.05dB`、`r=0.999844`；`hybrid`（Generator 走 Vulkan，其余 CPU）`max_abs_diff=0.009809`、`SNR=34.88dB`、`r=0.999838`；`vulkan`（三阶段全 Vulkan）`max_abs_diff=0.009445`、`SNR=35.26dB`、`r=0.999851`；阶段一致性 ContentVec `mad=0.000131`、Generator `mad=0.005758`、RMVPE `pitch` 0/898 帧不一致（`pitchf` `mad=0.1115Hz`，偏离 0.05 阈值已记录）；Faiss 索引混合 `mad=0.000001`；`rnd` 与 numpy 逐位一致；`cpu` 两次运行 0 样本差异（确定性）。
- 性能未达规格门禁：`cpu` 离线 `rtf≈7.3`（实测 21.96s / 3s 音频）；`hybrid` `rtf≈15.1`（45.4s）；Vulkan Generator 离线 T=898 单次约 46.9s。规格性能门禁未满足（见审计报告的未达成项）。

## 接口

- CLI `irvc-v2 convert` 与 `irvc-v2 bench`（详见 `docs/spec.md`）。
- 后端选择 `--backend cpu|vulkan|hybrid|auto`；`vulkan`/`hybrid` 在加载模型参数之前检查 Vulkan 设备，无设备时输出 `error: backend: ...` 退出码 1 且不写输出文件；`auto` 无设备时日志说明选 `cpu` 后继续。
- 公开 API：`irvc_graph::Graph`（`from_file`/`from_model`/`run`/`run_profiled`）、`irvc_backend::Backend` trait、`irvc_cpu::CpuBackend`、`irvc_vulkan::VulkanBackend`、`irvc_pipeline::pipeline::{OfflinePipeline, StageBackends}`。

## 模块

| crate | 职责 |
|---|---|
| `irvc-core` | `Error`、`Tensor`/`TensorData`/`DType`、形状与广播工具 |
| `irvc-onnx` | 最小 protobuf wire 解析器 + ONNX proto 子集 |
| `irvc-backend` | `Backend` trait 与属性/操作类型 |
| `irvc-cpu` | CPU 内核（conv/convtranspose 1D/2D、matmul/gemm、elem、norm、gru、resize、runtime 分派 AVX-512/AVX2 SIMD） |
| `irvc-vulkan` | Vulkan compute 后端（13 个 GLSL 计算着色器、缓冲池、管线缓存、13 个 Backend 方法） |
| `irvc-graph` | ONNX 图加载与执行（宿主形状算子 + 后端重算子）、每节点计时 |
| `irvc-pipeline` | 离线管线（WAV、重采样、padding、mel、F0 解码/量化/中值滤波、Faiss IWFl 索引、后处理、参数/模型元数据） |
| `irvc-cli` | `irvc-v2` 二进制（convert/bench） |

## 决策

- 选 Rust；不引入 ONNX Runtime / wgpu / IREE / OpenVINO；自有 ONNX protobuf 解析、图执行与 CPU/Vulkan 内核。
- 重计算算子（Conv/ConvTranspose/MatMul/Gemm/LayerNorm/Softmax/InstanceNorm/AveragePool/GRU/Unary/Binary/Reduce/Resize）按节点路由到所选后端；形状/元数据算子（Shape/Reshape/Transpose/Slice/Concat/Pad/Gather/Cast/Where/比较/CumSum/ScatterND/Random 等）在宿主执行。
- `Graph::run` 每次运行重置图内 RNG 状态，保证重复运行确定性。
- 目标设备：AMD Ryzen AI 9 HX 370（AVX-512）+ Radeon 890M（Vulkan RADV）。

## 未决

- 性能门禁未达成（CPU/hybrid/Vulkan 均远慢于 `docs/spec.md` 中的门限），需要后续优化批次（线程池、Vulkan 设备常驻执行与分块卷积/GEMM、避免逐节点上传下载）。
- 实时链路（里程碑 2）尚未开始。
- `pitchf` 阶段一致性 `max_abs_diff=0.1115Hz` 超出严格 0.05 阈值（`pitch` 0 帧不一致），需与用户确认规格口径。
