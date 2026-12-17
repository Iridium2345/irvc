# 纲要：Iridium-RVC-v2

> 只写当前已落地且仍成立的事实。

## 现状

- 工作区 `Iridium-RVC-v2/`（Rust edition 2024）已落地离线变声管线：三张模型图（ContentVec / RMVPE / Generator）由自有 ONNX wire 解析器读取 `.onnx` 权重，在自有图执行器上与 `CpuBackend`（AVX-512/AVX2/标量内核）和 `VulkanBackend`（原生 Vulkan compute，ash 0.38，SPIR-V 由 glslc 构建期编译）两种计算后端上执行。
- 离线转换质量已过 B1：`cpu` 全链 `max_abs_diff=0.009252`、`SNR=35.25dB`、`r=0.999851`；`hybrid`（Generator 走 Vulkan，其余 CPU）`max_abs_diff=0.009355`、`SNR=35.24dB`、`r=0.999851`；`vulkan`（三阶段全 Vulkan）`max_abs_diff=0.009446`、`SNR=35.09dB`、`r=0.999845`；阶段一致性 ContentVec `mad=0.000147`、Generator `mad=0.005758`、RMVPE `pitchf` `max_abs_diff=0.111420Hz`/`SNR=92.06dB`/`r=0.999183`、`pitch` 0/898 帧不一致（`pitchf` 偏离 0.05 阈值已记录）；Faiss 索引混合 `mad=0.000001`；`rnd` 与 numpy 逐位一致；`cpu` 两次运行 0 样本差异（确定性）。
- 性能：离线 `convert`（`fixtures/golden/test_input.wav`，12 核 taskset，release）实测 `cpu` `rtf=1.54`（4612ms）、`hybrid` `rtf=0.86`（2569ms）、`vulkan` `rtf=1.51`（4529ms）。`bench` 同机同口径（contentvec 窗口 16000、rmvpe/generator T=64）：cpu contentvec 124.1ms/111.8 GFLOP/s、rmvpe 78.4ms/58.7 GFLOP/s、generator 216.0ms/278.5 GFLOP/s；vulkan contentvec 269.3–272.5ms/50.9–51.5 GFLOP/s、rmvpe 79.1–87.8ms/52.3–58.1 GFLOP/s、generator 89.5–95.6ms/629.4–672.1 GFLOP/s；hybrid generator 92.0ms/653.7 GFLOP/s。实时口径 `bench --scenario realtime`（预算每 hop）：cpu `hop_ms` 231.4（门禁 ≤330，通过，`rtf=0.701`）；hybrid `hop_ms` 144.5（门禁 ≤165，通过，`rtf=0.438`）；vulkan `hop_ms` 163.8–168.3（门禁 ≤165，在阈值边缘，多次运行中多数略超）。Vulkan 宿主边界搬运计数（单次新运行）：contentvec 5280 样本 uploads 373 / downloads 2 / batches 11，rmvpe T=64 uploads 265 / downloads 7 / batches 10，generator T=34 uploads 400 / downloads 15 / batches 17。单次 `run_profiled`（12 核）：RMVPE T=64 实测 56–64ms（Conv 41–53ms、ConvTranspose ~14ms、GRU 2–3ms、Relu 2–3ms、Pad/Add ~1ms）；ContentVec 16000 样本实测 101–105ms（MatMul 83ms、Conv 21ms）。剩余热点：`cpu` 侧 ContentVec 的 MatMul/Conv 与 RMVPE 的 Conv/ConvTranspose2D，以及 generator 阶段；Vulkan 侧剩余宿主边界的 `BatchNormalization`（RMVPE 6 节点，~11ms）与 generator 的掩码/标量算子（`Where`/`Split`/`Equal`/`CumSum`）。

## 接口

- CLI `irvc-v2 convert` 与 `irvc-v2 bench`（详见 `docs/spec.md`）。
- 后端选择 `--backend cpu|vulkan|hybrid|auto`；`vulkan`/`hybrid` 在加载模型参数之前检查 Vulkan 设备，无设备时输出 `error: backend: ...` 退出码 1 且不写输出文件；`auto` 无设备时日志说明选 `cpu` 后继续。
- 公开 API：`irvc_graph::Graph`（`from_file`/`from_model`/`run`/`run_profiled`）、`irvc_backend::Backend` trait（含默认返回 `None` 的 `device_exec()`）、`irvc_backend::DeviceExec`/`DevTensor`、`irvc_cpu::CpuBackend`、`irvc_vulkan::VulkanBackend`（`new`/`device_name`/`stats`，同时实现 `Backend` 与 `DeviceExec`）、`irvc_pipeline::pipeline::{OfflinePipeline, StageBackends}`。

## 模块

| crate | 职责 |
|---|---|
| `irvc-core` | `Error`、`Tensor`/`TensorData`/`DType`、形状与广播工具 |
| `irvc-onnx` | 最小 protobuf wire 解析器 + ONNX proto 子集 |
| `irvc-backend` | `Backend` trait 与属性/操作类型；`DeviceExec` trait + `DevTensor` 句柄（设备驻留张量的上传/下载/视图/释放与 18 个设备算子，含数据搬运算子与 `PadSpec`/`SliceSpec`、`DEVICE_MAX_RANK`) |
| `irvc-cpu` | CPU 内核：共享微瓦片核（`kernels/`，AVX-512 8x32 / AVX2 4x16 / 标量三层，支持调用方给定 A/B 步长）；1D Conv/ConvTranspose、2D Conv（im2col 面板隐式 GEMM）与 matmul/gemm 建立在其上；GRU 的输入投影走稠密乘积、时间递推走 `simd::gemv`（AVX-512/AVX2/标量）；average_pool 含 2x2/stride2 快路径；`par/` 为按行块分块的常驻工作线程池（`par_rows`/`par_parts`，`par_parts` 低于 `1<<18` 元素单线程）；`simd/` 提供 runtime 分派的逐元素 SIMD（覆盖 Exp/Erf/Tanh/Sigmoid/Sqrt 等超越一元算子与标量/广播二元操作数、行求和）与 `gemv`；`elem/` 广播按维合并后向量化、末尾连续轴归约向量化；2D ConvTranspose、norm 其余算子、resize 保持原直接实现 |
| `irvc-vulkan` | Vulkan compute 后端：17 个 GLSL 计算着色器（conv/convtranspose/gemm 为 64x64 共享内存分块隐式 GEMM；pad/slice/transpose/copy/gather 为设备数据搬运算子，Concat 用 copy 逐输入写入同一输出缓冲、Gather 索引以 u32 词存入普通设备槽；其余 1-D 逐元素类；参数走 push constant），设备驻留张量槽表 + 引用计数，缓冲池（批量刷新后回收复用）、每 shader 管线缓存 + `vk::PipelineCache`、单批命令缓冲 + 屏障，`VkStats` 计数器；`Backend` 宿主包装与 `DeviceExec` 设备路径 |
| `irvc-graph` | ONNX 图加载与执行（宿主算子 + 后端重算子）、张量放置（`Host`/`Device`，权重跨 run 驻留缓存，元数据算子 `Identity`/`Shape`/`Cast`/`Reshape`/`Unsqueeze`/`Squeeze` 走视图不搬运；数据搬运算子 `Pad`(constant)/`Slice`/`Transpose`/`Concat`/`Gather` 在设备路径按张量放置路由到设备实现，形状计划与宿主共用 `host_ops` 校验）、每节点计时；宿主 Expand/Where/Compare/ConstantOfShape/CumSum/ScatterND/Range/Split/Cast/BatchNormalization 走直接循环与连续块拷贝 |
| `irvc-pipeline` | 离线管线（WAV、重采样、padding、mel、F0 解码/量化/中值滤波、Faiss IWFl 索引、后处理、参数/模型元数据） |
| `irvc-cli` | `irvc-v2` 二进制（convert/bench） |

## 决策

- 选 Rust；不引入 ONNX Runtime / wgpu / IREE / OpenVINO；自有 ONNX protobuf 解析、图执行与 CPU/Vulkan 内核。
- 重计算算子（Conv/ConvTranspose/MatMul/Gemm/LayerNorm/Softmax/InstanceNorm/AveragePool/GRU/Unary/Binary/Reduce/Resize）与数据搬运算子（Pad 的 constant 模式、Slice、Transpose、Concat、Gather）按节点路由到所选后端；数据搬运算子在 F32 数据、rank ≤ 6、输出元素数 > 0 且参数可在宿主取得时在设备执行（结果与宿主实现逐位一致），否则仍在宿主执行。形状/元数据算子（Shape/Reshape/Unsqueeze/Squeeze 走视图；Cast/Where/比较/Expand/ConstantOfShape/CumSum/ScatterND/Range/Split/Random/BatchNormalization 等）在宿主执行。后端实现 `DeviceExec` 时，图执行器把重计算算子的输入/输出留在设备上（参数一次上传、权重跨 run 缓存、图输出一次性下载），宿主算子边界按需显式下载/上传；无 `DeviceExec` 的后端（`CpuBackend`）保持宿主张量路径。
- Vulkan 设备缓冲选 `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED` 内存类型（实测读回 16-20 GB/s，未缓存型仅 0.2 GB/s），着色器参数用 push constant（≤32 个 u32），同一批内多次派发共享一个命令缓冲并插入 shader-write 屏障，宿主访问点（下载/上传/批满）刷新等待栅栏。
- `Graph::run` 每次运行重置图内 RNG 状态，保证重复运行确定性。
- 目标设备：AMD Ryzen AI 9 HX 370（AVX-512）+ Radeon 890M（Vulkan RADV）。

## 未决

- 实时性能门禁（`bench --scenario realtime`，预算每 hop）：`cpu` 231.4ms（≤330）与 `hybrid` 144.5ms（≤165）通过；`vulkan` 163.8–168.3ms 在 ≤165ms 阈值边缘，多次运行结果摆动在通过/超出之间。下一步：`cpu` 侧 ContentVec 的 MatMul/Conv 与 RMVPE 的 Conv/ConvTranspose2D、generator 阶段；Vulkan 侧剩余宿主边界（RMVPE 的 `BatchNormalization`、generator 的 `Where`/`Split`/`Equal`/`CumSum`）。
- `Tensor` 的 `Reshape`/`Unsqueeze`/`Squeeze` 仍复制数据（contentvec Reshape ~0.8ms）；消除需共享存储视图，属架构级改动。
- 实时链路（里程碑 2）尚未开始。
- `pitchf` 阶段一致性 `max_abs_diff=0.1115Hz` 超出严格 0.05 阈值（`pitch` 0 帧不一致），需与用户确认规格口径。
