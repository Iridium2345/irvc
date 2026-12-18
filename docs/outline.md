# 纲要：Iridium-RVC-v2

> 只写当前已落地且仍成立的事实。

## 现状

- 工作区 `Iridium-RVC-v2/`（Rust edition 2024）已落地离线变声管线：三张模型图（ContentVec / RMVPE / Generator）由自有 ONNX wire 解析器读取 `.onnx` 权重，在自有图执行器上与 `CpuBackend`（AVX-512/AVX2/标量内核）和 `VulkanBackend`（原生 Vulkan compute，ash 0.38，SPIR-V 由 glslc 构建期编译）两种计算后端上执行。
- 离线转换质量已过 B1：`cpu` 全链 `max_abs_diff=0.009444`、`SNR=35.12dB`、`r=0.999846`；`hybrid`（Generator 走 Vulkan，其余 CPU）`max_abs_diff=0.009626`、`SNR=35.07dB`、`r=0.999845`；`vulkan`（三阶段全 Vulkan）`max_abs_diff=0.009446`、`SNR=35.09dB`、`r=0.999845`；阶段一致性 ContentVec `mad=0.000147`、Generator `mad=0.005758`、RMVPE `pitchf` `max_abs_diff=0.111420Hz`（相对 0.1% 容差内）/`SNR=92.06dB`/`r=0.999183`、`pitch` 0/898 帧不一致；Faiss 索引混合 `mad=0.000001`；`rnd` 与 numpy 逐位一致；`cpu` 两次运行 0 样本差异（确定性）。
- 性能（本轮实测，`taskset -c 0-11`，release）：
  - `bench --scenario realtime`（0.33 s 窗：ContentVec 5280 样本、RMVPE T=64、Generator T=34，`taskset -c 0-11`，release，末次实测）：阶段口径 `cpu` `hop_ms=172.8`（≤200，通过）、`hybrid` `hop_ms=94.3`（≤90，超）、`vulkan` `hop_ms=149.3`（≤90，超）；跨 hop 流水线口径 `cpu` `pipe_hop_ms=134.5`（≤180，通过）、`hybrid` `pipe_hop_ms=85.5`（≤50，超）、`vulkan` `pipe_hop_ms=173.5`（≤50，超）。
  - `bench` 阶段（contentvec 5280 样本；rmvpe T=64；generator T=34，末次实测）：cpu contentvec 36.4 ms、rmvpe 50.3 ms、generator 127.9 ms；hybrid contentvec 45.8 ms、rmvpe 50.9 ms（cpu）、generator 56.9 ms（vulkan）；vulkan contentvec 97.4 ms、rmvpe 76.8 ms、generator 57.2 ms。
  - 跨 hop 流水线：`HopPipeline::run` 把 hop k 的 generator 与 hop k+1 的 front（ContentVec+RMVPE+index+protect+rnd）重叠调度；`bench --scenario realtime` 输出 `pipeline ... pipe_hop_ms=… budget_ms=… pipe_rtf=… pipe_gate=…`。
  - Vulkan 宿主边界搬运计数（单次运行，warm）：contentvec 5280 样本 uploads 2 / downloads 2（feed + [1,16,768] 上传；[1,16] mask 链 + 输出下载）；rmvpe T=64 uploads 1 / downloads 1；generator T=34 uploads 9 / downloads 1。仍剩的宿主节点：generator `RandomNormalLike`（宿主 RNG，输出上传）与 `ConstantOfShape`（float32 输出供宿主 Where 链）；设备路径新增 `BatchNormalization`、`Equal`/`Less`/`Greater`、`Where`、`CumSum`（与宿主逐位一致）。
  - 已试且不成立的方向：同图 CPU/GPU 双设备数据并行切分（一次 1-D Conv 按输出通道 70/30 切给 GPU、CPU，测 T=34/170/340：65.1/181.0/335.4 ms → 89.3/296.1/561.2 ms，数值一致 mad=0 但全为负收益）；Vulkan conv 共享分块 vec4 重写（T=340 GFLOP/s 472→444/269，已回退）。
  - 剩余热点：`cpu` 侧 rmvpe Conv（124 个 conv 中 31 个 512→512 约 13.5 ms，其余小通道形状 63–167 GF/s）、contentvec MatMul（85 次约 24.8 ms，权重带宽受限）、generator CPU；Vulkan 侧 generator 一轮 55 ms 中设备计算约 3 ms，其余是 718 次 dispatch 的固定开销，阶段 GFLOP/s 约 520–585（峰值 3.7 TFLOP/s）。
- 质量：离线全链 B1 与阶段一致性数值未变（本批未改阈值与模型结构）；cpu 确定性 0 样本差异。

## 接口

- CLI `irvc-v2 convert` 与 `irvc-v2 bench`（详见 `docs/spec.md`）。
- 后端选择 `--backend cpu|vulkan|hybrid|auto`；`vulkan`/`hybrid` 在加载模型参数之前检查 Vulkan 设备，无设备时输出 `error: backend: ...` 退出码 1 且不写输出文件；`auto` 无设备时日志说明选 `cpu` 后继续。
- 公开 API：`irvc_graph::Graph`（`from_file`/`from_model`/`run`/`run_profiled`）、`irvc_backend::Backend` trait（含默认返回 `None` 的 `device_exec()`）、`irvc_backend::DeviceExec`/`DevTensor`、`irvc_cpu::CpuBackend`、`irvc_vulkan::VulkanBackend`（`new`/`device_name`/`stats`，同时实现 `Backend` 与 `DeviceExec`）、`irvc_pipeline::pipeline::{OfflinePipeline, StageBackends}`。

## 模块

| crate | 职责 |
|---|---|
| `irvc-core` | `Error`、`Tensor`/`TensorData`/`DType`、形状与广播工具 |
| `irvc-onnx` | 最小 protobuf wire 解析器 + ONNX proto 子集 |
| `irvc-backend` | `Backend` trait 与属性/操作类型；`DeviceExec` trait + `DevTensor` 句柄（设备驻留张量的上传/下载/视图/释放与 21 个设备算子，含 `compare`/`select`/`cumsum` 与数据搬运算子、`PadSpec`/`SliceSpec`、`DEVICE_MAX_RANK`） |
| `irvc-cpu` | CPU 内核：共享微瓦片核（`kernels/`，AVX-512 8x32 / AVX2 4x16 / 标量三层，支持调用方给定 A/B 步长）；1D Conv/ConvTranspose、2D Conv（im2col 面板隐式 GEMM；整幅面板装得下时乘积直接写 `y`，装不下才按位置分块并拷贝回，面板上限 16 MiB）与 matmul/gemm 建立在其上；matmul 在行块任务数少于线程数时按列带并行切分；2D ConvTranspose 按输出相位分解走稠密乘积；GRU 的输入投影走稠密乘积、时间递推走 `simd::gemv`（AVX-512/AVX2/标量）；average_pool 含 2x2/stride2 快路径；`par/` 为按行块分块的常驻工作线程池（`par_rows`/`par_parts`，块数按 `OVERCOMMIT`=3 超额分派给共享队列，使算力更强的大核多拿块；提交线程在自己这次提交未完成时也从同一队列取任务，队列空时才等完成条件变量；`par_parts` 的分区阈值 `PAR_MIN_ELEMS`=1<<19，以下留在单线程）；`scratch` 为每线程复用的 conv 面板与输出暂存缓冲；`simd/` 提供 runtime 分派的逐元素 SIMD 与 `gemv`；`elem/` 广播按维合并后向量化、末尾连续轴归约向量化 |
| `irvc-vulkan` | Vulkan compute 后端：20 个 GLSL 计算着色器（conv/convtranspose/gemm 为 64x64 共享内存分块隐式 GEMM；pad/slice/transpose/copy/gather 为设备数据搬运算子，Concat 用 copy 逐输入写入同一输出缓冲、Gather 索引以 u32 词存入普通设备槽；cmp/select/cumsum 为比较/选择/前缀和；其余 1-D 逐元素类；参数走 push constant），共享设备态（设备/布局/管线缓存/每 shader 管线/分片设备张量槽表 + 引用计数/`vk::PipelineCache`/原子 `VkStats`）与每 compute 队列一个执行上下文（队列/命令缓冲/栅栏/描述符池/本地管线表/本地缓冲池（批量刷新后回收复用）/批次状态），调用线程轮转绑定一个上下文（超过上下文数时共享，靠该上下文的互斥串行化）；`Backend` 宿主包装与 `DeviceExec` 设备路径 |
| `irvc-graph` | ONNX 图加载与执行（宿主算子 + 后端重算子）、张量放置（`Host`/`Device`，权重跨 run 驻留缓存，宿主计算的小常量（≤4096 个 F32 元素）按值缓存跨 run 复用（feed 不缓存），元数据算子 `Identity`/`Shape`/`Cast`/`Reshape`/`Unsqueeze`/`Squeeze` 走视图不搬运；数据搬运算子 `Pad`(constant)/`Slice`/`Transpose`/`Concat`/`Gather`/`Split` 在设备路径按张量放置路由到设备实现，形状计划与宿主共用 `host_ops` 校验；`BatchNormalization`/`Equal`/`Less`/`Greater`/`Where`/`CumSum` 在 F32 且形状在设备限制内时路由到设备，`ReduceMean`/`ReduceSum` 要求设备输入）、每节点计时；宿主 Expand/ConstantOfShape/ScatterND/Range/Cast 走直接循环与连续块拷贝 |
| `irvc-pipeline` | 离线管线（WAV、重采样、padding、mel、F0 解码/量化/中值滤波、Faiss IWFl 索引、后处理、参数/模型元数据）；`HopPipeline::run` 跨 hop 重叠调度（front 前置线程 + generator 主线程，有界队列） |
| `irvc-cli` | `irvc-v2` 二进制（convert/bench） |

## 决策

- 选 Rust；不引入 ONNX Runtime / wgpu / IREE / OpenVINO；自有 ONNX protobuf 解析、图执行与 CPU/Vulkan 内核。
- 重计算算子（Conv/ConvTranspose/MatMul/Gemm/LayerNorm/Softmax/InstanceNorm/AveragePool/GRU/Unary/Binary/Reduce/Resize，以及 F32 且 rank ≤ 6、元素数 > 0 时的 Equal/Less/Greater/Where/CumSum/BatchNormalization）与数据搬运算子（Pad 的 constant 模式、Slice、Transpose、Concat、Gather、Split）按节点路由到所选后端；数据搬运算子在 F32 数据、rank ≤ 6、输出元素数 > 0 且参数可在宿主取得时在设备执行（结果与宿主实现逐位一致），否则仍在宿主执行；`ReduceMean`/`ReduceSum` 只接设备输入，宿主产出的常量链留在宿主。形状/元数据算子（Shape/Reshape/Unsqueeze/Squeeze 走视图；Cast/Expand/ConstantOfShape/ScatterND/Range/Random 等）在宿主执行，`Cast`（to=F32）与 `RandomNormalLike` 只读形状或走视图。后端实现 `DeviceExec` 时，图执行器把重计算算子的输入/输出留在设备上（图输入每 run 上传、权重跨 run 缓存、图输出一次性下载），宿主算子边界按需显式下载/上传；无 `DeviceExec` 的后端（`CpuBackend`）保持宿主张量路径。
- Vulkan 设备缓冲选 `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED` 内存类型（实测读回 16-20 GB/s，未缓存型仅 0.2 GB/s），着色器参数用 push constant（≤32 个 u32），同一批内多次派发共享一个命令缓冲；每个派发只在它与未加栅栏的先前派发共享缓冲区（读被写、写被读、写被写）时插入一次 shader-write 屏障，宿主访问点（下载/上传/批满）刷新等待栅栏。每批最多录制 `BATCH_DISPATCHES`=64 次派发即提交（描述符池仍按 `MAX_SETS`=1024 分配）：派发数按 GPU 时间自适应不可行，同一次运行内相邻派发的 GPU 耗时相差一个数量级以上（generator T=898 实测：前 448 次共 57 ms，后 270 次 775 ms，单次最重 2.9 ms），64×2.9 ms 仍在驱动看门狗（~2 s，超过即 radv context lost）一个数量级以下。执行上下文数取所选 compute 队列家族的队列数（上限 4）；持有张量句柄的 slot 在共享槽表里，任何上下文的队列都能使用同一缓冲。
- 设备路径的激活折叠：`Conv` 的唯一消费者是 `Relu`/`LeakyRelu`（该激活的输入就是 conv 输出、且不是图输出）时，激活记入 `ConvAttr::epilogue`，由 conv 内核在写回输出时施加（Vulkan conv shader 按 push constant 的 epilogue 码与 alpha 应用；CPU conv 收到非空 epilogue 显式返回错误），该激活节点改为把输入值直接移交给自己的输出，不产生派发。折叠只在后端有设备内存时启用：宿主侧激活本身就是对已完成缓冲区的一趟并行遍历，折叠没有收益。generator T=34 因此少 42 次派发、42 道屏障（718→676 派发）。
- `Graph::run` 每次运行重置图内 RNG 状态，保证重复运行确定性。
- 目标设备：AMD Ryzen AI 9 HX 370（AVX-512）+ Radeon 890M（Vulkan RADV）。CPU 为大小核异构：cpu0-3 大核（最高 5.16 GHz）、cpu4-11 小核（最高 3.29 GHz，算力约大核一半）；12 逻辑 CPU 内无 SMT 兄弟（SMT 兄弟在 12-23）。

## 未决

- 实时性能门禁（`bench --scenario realtime`，预算每 hop）：阶段口径 `cpu`、`hybrid`、`vulkan` 与跨 hop 流水线口径的记录数值见第 10 行；三者中只有 `cpu` 两口径在门禁内。
  - `hybrid` 实测（`taskset -c 0-11`，release，多次运行）：阶段 hop 89–98 ms（门禁 ≤90）、流水线 hop 82–86 ms（门禁 ≤50）。流水线 hop 由 CPU 前端墙钟决定：contentvec 单跑 40–45 ms、rmvpe 单跑 44–50 ms，同进程并发（共用一个 12 线程池）时各自变慢（contentvec 53 ms / rmvpe 64 ms）合计 ~82 ms；generator（Vulkan 47–50 ms）被前端盖住。把 contentvec（101 ms）或 rmvpe（69 ms）搬到 GPU 都更慢，故现有分工（前端 CPU + Generator Vulkan）里前端 CPU 是短板。
  - 候选（按估计收益上限排序，均未实施）：
    1. 前端提交开销：hybrid bench 一轮（reps=1 → 2 跳）CPU 线程池共 1828 次提交、合计 257.6 ms（含实际计算），其中 <50 µs 的短提交 716 次合计 21.1 ms，即 ~10.5 ms/跳 是唤醒延迟主导的部分；按模型单跑（op_profile）：rmvpe T=64 483 次 / 84.2 ms（368 次短提交 6.8 ms），contentvec 1 s 295 次 / 27.6 ms（153 次 4.0 ms）。上限 ~10 ms/跳。方向：减少提交次数或降低单次唤醒成本。
    2. contentvec MatMul（85 次 23 ms，`m=33` skinny）：实测 33×768×768 为 0.208 ms；流量模型 B 2.36 MB + A 0.10 MB×12 线程 = 3.58 MB → 17 GB/s（DRAM 峰值 28–31 GB/s），A 小得本就常驻 cache，带数多少不改变总流量。上限：按全带宽算只需 0.128 ms，每形状 -0.08 ms，×85 次 ≈ **7 ms**。方向：让 B 按行连续流式读（split-K 或重排 B 遍历）。
    3. rmvpe 512→512 3×3 conv：共 31 个节点（经图统计核实），实测 0.505 ms × 31 = 15.7 ms（占 rmvpe conv 合计 38.2 ms 的 41%）；每节点权重 9.4 MB，31 节点不共享权重 → 权重流量 292 MB/跳，按 28 GB/s 下界 ~10.4 ms，实测 15.7 ms，离带宽下界只差 1.5 倍。微瓦片 `nr=32`/AVX-512：`n_pos=8` 时第二个 zmm 整段 mask 为 0 仍然发 FMA（只能用 8/32 通道）。上限估计 **~5 ms**（需为窄 n 增 `mr` 或单排一 zmm 的窄瓦片）。
    4. Vulkan generator 每轮 676 次 dispatch（激活折叠后）、547 道屏障，conv 是主要 GPU 时间（`conv` shader 内层已用 vec4 shared 加载，T=34 的 conv 吞吐 557–1286 GFLOP/s）；conv 网格受 workgroup 数限制（1 组 19 GFLOP/s、8 组 471、64 组 899），generator 多是 T=34 小通道只有 1–8 组，需缩小 64×64 瓦片。
    5. 逐元素链未融合（generator 130 对、rmvpe 57 对）。
    6. `Tensor` 的 `Reshape`/`Unsqueeze`/`Squeeze` 仍复制数据（contentvec Reshape ~0.8 ms）；消除需共享存储视图，属架构级改动。
- 已试且不成立的方向（均经 A/B 实测后回退，不重做）：同图 CPU/GPU 数据并行切分；原子游标线程池（contentvec 36.9 → 111 ms）；前端两阶段顺序执行（流水线 hop 85.7 → 116.2 ms）；直接 3×3 卷积（无差异）；线程数调优（流水线 hop 不降）；线程池 lane 分区（并发 65.7 → 64.4 ms，`pipe_hop_ms` 83.0 → 86.5）；worker 数改为 `threads()-1`（无差异）；matmul 列带加宽（无差异）。
- 真实长音频下 `vulkan` 后端失查（已归因，未修）：`../real-test.wav`（16.59 s / 48 kHz，padding 后 40 kHz 903600 样本 → 16 kHz 361440 → ContentVec 序列 1129 → RMVPE 序列 2272）触发 radv context lost（`The CS has been cancelled because the context is lost. This context is guilty of a hard recovery.`）并在 `libvulkan_radeon.so` 内 SIGSEGV（exit 139）、不写输出文件；同一输入 `hybrid`（rtf 0.33–0.36）与 `cpu`（rtf 0.73）均正常且两者输出一致（mad=0.002003、SNR=60.13、r=1.000000）。
  - 根因（实测，见 `notes/irvc-vulkan-context-lost.md`）：RMVPE 的 GRU 派发在设备上由 1 个 workgroup 串行整个序列（`gru.comp:38`，`for step in 0..seq`），seq=2272 时单次派发 1.10–1.22 s（seq=512 时 0.24–0.29 s，线性），构成 rmvpe 最后一批（39 次派发）的 ~95%；同时 `convert` 的 `run_front` 用 `thread::scope` 让 contentvec 与 rmvpe 两个队列并行，contentvec 的 64 次派发批（0.64–0.96 s）与 rmvpe 批分时同一 GPU，把该批墙钟从 ~1.0–1.5 s 拉长到 2.03 s，越过 amdgpu ring 看门狗（~2 s）；内核复位 compute ring（`ring comp_1.1.1 timeout` → ring reset succeeded → `device wedged`）后面上进程继续，下一次提交在 radv 内崩溃，调用方拿不到 `VK_ERROR_DEVICE_LOST`。
  - 贡献因子：`BATCH_DISPATCHES`=64（`vk/mod.rs:73`）只限派发次数不限 GPU 时间，其依据 `cap_tests.rs:13-16` 的“最重单次派发 2.9 ms”只测了 generator，对 rmvpe GRU 差 ~400 倍。串行 `run_front` 的 A/B 对照（临时改，已回退）同命令成功（rtf=0.816）。
  - 候选修正（未实施）：记录时对已知大派发（GRU 知道自己的 seq）强制先/后冲刷；或按 GPU 时间界批（曾经的 `adapt_limit` 方案因此前探针测得 314,916 workgroup 耗时 723 ms 反而低于 6,945,484 workgroup 的 206 ms 而不可靠，已删除）；或 `--backend vulkan` 下前端串行。失败后 GPU 自动恢复，`hybrid` golden 复跑 mad=0.009626 正常。
- 实时链路（里程碑 2）尚未开始；`HopPipeline::run` 为其调度骨架。
