# 纲要：Iridium-RVC-v2

> 只写当前已落地且仍成立的事实。

## 现状

- 工作区 `Iridium-RVC-v2/`（Rust edition 2024）已落地离线变声管线：三张模型图（ContentVec / RMVPE / Generator）由自有 ONNX wire 解析器读取 `.onnx` 权重，在自有图执行器上与 `CpuBackend`（AVX-512/AVX2/标量内核）和 `VulkanBackend`（原生 Vulkan compute，ash 0.38，SPIR-V 由 glslc 构建期编译）两种计算后端上执行。
- 离线转换质量已过 B1（golden 夹具已按 16 kHz 高通重导，配置 `irvc-v2.toml`）：`cpu` 全链 `max_abs_diff=0.008578`、`SNR=36.13dB`、`r=0.999878`；`hybrid`（Generator 走 Vulkan，其余 CPU）`max_abs_diff=0.008389`、`SNR=36.35dB`、`r=0.999884`；`vulkan`（三阶段全 Vulkan）`max_abs_diff=0.008632`、`SNR=36.01dB`、`r=0.999875`；`highpass=false` 时 `cpu` 仍对旧夹具 B1：`max_abs_diff=0.009444`、`SNR=35.12dB`、`r=0.999846`；阶段一致性 ContentVec `mad=0.000083`、Generator `mad=0.003590`（vulkan `0.003659`）、RMVPE `pitchf` `max_abs_diff=0.038956Hz`（相对 0.1% 容差内）/`pitch` 0/898 帧不一致；Faiss 索引混合 `mad=0.000001`；`rnd` 与 numpy 逐位一致；`cpu` 两次运行 0 样本差异（确定性）。
- 性能（本轮实测，`taskset -c 0-11`，release）：
  - `bench --scenario realtime`（0.33 s 窗：ContentVec 5280 样本、RMVPE T=64、Generator T=34，`taskset -c 0-11`，release；2026-12-19 主机负载 3–5 下的实测）：阶段口径 `cpu` `hop_ms=120.1`（≤200，通过）、`hybrid` `hop_ms=71.4–78.4`（≤90，通过）、`vulkan` `hop_ms=147.8`（≤90，超）；跨 hop 流水线口径 `cpu` `pipe_hop_ms=103.0`（≤180，通过）、`hybrid` `pipe_hop_ms=58.1–75.8`（≤50，超）、`vulkan` `pipe_hop_ms=212.3`（≤50，超）。主机负载 60–90 时同样命令曾测得 `cpu` 133.4–307.4 / `hybrid` 82.3–91.0 / `vulkan` 237.6–247.4，两级噪声下量级差异大。
  - 真实音频推理（`../real-test.wav`，16.59 s、48 kHz → 40 kHz）：2026-12-19 主机负载 3–5 下 `convert` 实测 `cpu` `rtf=0.710`、`hybrid` `rtf=0.343`、`vulkan` `rtf=0.779`（三个后端均正常完成）；与缓存改动前的输出逐位一致（`hybrid` mad=0.000000，`vulkan` mad=0.000000），`cpu` vs `hybrid` mad=0.002003 / SNR 60.13 / r=1.000000。
  - `bench` 阶段（realtime 窗，同次实测）：cpu contentvec 25.3 ms、rmvpe 29.3 ms、generator 90.8 ms；hybrid contentvec 25.9–30.9 ms、rmvpe 28.7 ms（cpu）、generator 45.5–47.5 ms（vulkan）；vulkan contentvec 100.8 ms、rmvpe 63.2 ms、generator 47.1 ms。
  - 跨 hop 流水线：`HopPipeline::run` 把 hop k 的 generator 与 hop k+1 的 front（ContentVec+RMVPE+index+protect+rnd）重叠调度；`bench --scenario realtime` 输出 `pipeline ... pipe_hop_ms=… budget_ms=… pipe_rtf=… pipe_gate=…`。
  - Vulkan 宿主边界搬运计数（单次运行，warm）：contentvec 5280 样本 uploads 2 / downloads 2（feed + [1,16,768] 上传；[1,16] mask 链 + 输出下载）；rmvpe T=64 uploads 1 / downloads 1；generator T=34 uploads 9 / downloads 1。仍剩的宿主节点：generator `RandomNormalLike`（宿主 RNG，输出上传）与 `ConstantOfShape`（float32 输出供宿主 Where 链）；设备路径新增 `BatchNormalization`、`Equal`/`Less`/`Greater`、`Where`、`CumSum`（与宿主逐位一致）。
  - 已试且不成立的方向：同图 CPU/GPU 双设备数据并行切分（一次 1-D Conv 按输出通道 70/30 切给 GPU、CPU，测 T=34/170/340：65.1/181.0/335.4 ms → 89.3/296.1/561.2 ms，数值一致 mad=0 但全为负收益）；Vulkan conv 共享分块 vec4 重写（T=340 GFLOP/s 472→444/269，已回退）；Vulkan conv 更大瓦片尝试（`TM=64/TN=128` 与 `TM=32/TN=128` 变体，测 256→256 k=11 len=340、128→128 k=11 len=3400、128→128 k=3 len=3400、64→64 k=11 len=6800、32→32 k=11 len=13600，耗时全为基线的 1.06–1.29 倍，寄存器/共享压力上升且工作组更少，已回退）。
  - 剩余热点：`cpu` 侧 rmvpe Conv（大部分小通道形状走默认 8x32 微瓦片，125–167 GF/s）、contentvec MatMul（85 次瘦长乘积走 128 列宽带路径，仍受权重带宽限制）、generator CPU；Vulkan 侧 generator 50–58 ms 中设备计算约 3 ms，其余是 676 次 dispatch 的固定开销，阶段 GFLOP/s 约 800–900（峰值 3.7 TFLOP/s）。
- 进程内缓存（已落地）：`OfflinePipeline::load` 经进程级产物缓存复用三张图、索引、模型元数据与 mel basis（键：canonical 路径 + 长度 + mtime 纳秒，图另加 rng_seed；容量 图 8 / index 2 / meta 8 / basis 4，FIFO 淘汰；取不到文件键时报 `Error::Io`）；`OfflinePipeline` 的 `contentvec`/`rmvpe`/`generator`/`mel_basis`/`index` 为 `Arc`；`bench` 的三次阶段加载与流水线加载共用同一批 `Arc<Graph>`。派生表复用：resample 相位权值表（按 `(in_sr,out_sr)`，最多 8 对，每表相位行上限 `MAX_PHASE_ROWS`=4096，LRU 淘汰，输出与原实现逐位相同）、ConvTranspose 打包权重缓存（`PackKey` 以指针/长度/kind/几何 dims 为桶键、条目持源权重复本逐位校验，上限 32 条且源浮点总数 ≤8Mi）、`mel` 的 FFT/Hann 与 `f0` 的 cents 映射一次性构建、`IvfFlatIndex::search` 用 `par_chunks` 复用进程级线程池。`irvc_pipeline::pipeline::clear_caches()` 清空全部缓存。
- 完整离线管线（已落地）：`highpass = true`（默认）时对 16 kHz 音频施加 5 阶 48 Hz Butterworth 高通（`audio::highpass_16k`，scipy `sosfiltfilt` 语义；contentvec 在 reflect_pad 前、f0 在 16k 重采样后；输入 ≤ 18 样本显式报 `Error::Params`），`highpass_parity` 夹具差 <1e-6；配置只读 TOML（唯一文件：仓根 `irvc-v2.toml`，`--config` 或 `IRVC_V2_CONFIG` 可改，不再读 JSON；平坦 `key = value`，`[table]`/重复键/非有限浮点/未知键/错类型/整数溢出/越界/负 `sid` 均报 `Error::Params`，`post_<效果>` 需 `post_process = true`）；新参数已接入：`f0_autotune`(+strength，Applio `note_dict` G1..C6 54 音表吸附)、`proposed_pitch`(+threshold，中位数 up_key ±12)、`clean_audio`(+strength，谱门限降噪)、`post_process`(+`post_reverb`/`post_limiter`/`post_gain`/`post_compressor`/`post_delay` 与各参)、`resample_sr`（>0 且 ≥16000 时输出重采样）、`export_format`（WAV/FLAC/MP3；MP3 非标准采样率显式重采样到 48 kHz）、`sid`（写入 generator 的 `ds`）；除 highpass 外全部默认关。真实音频 16.59 s 合集（`../real-test.wav`）全参数配置实测：`hybrid` `rtf=0.343`（5696.2 ms）、`cpu` `rtf=0.693`（11498.7 ms）；默认配置 `hybrid` `rtf=0.304`（5045.0 ms）。
- 质量：离线全链 B1 与阶段一致性数值见上；cpu 确定性 0 样本差异。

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
| `irvc-cpu` | CPU 内核：共享微瓦片核（`kernels/`，AVX-512 8x32 / AVX2 4x16 / 标量三层，支持调用方给定 A/B 步长）；另有宽瓦片 `kernels::wide`（AVX-512 2x128，面向 `m ≤ 56`、`n ≥ 768`、`k ≥ 512` 的瘦长乘积，按 128 列宽带与固定顺序 K 分块算部分和再归约）与窄瓦片 `kernels::narrow`（AVX2+FMA 8x8，面向 `n ≤ 8` 的乘积，如 rmvpe 的 512→512 3x3 conv），两者都要求行主序操作数且仅在有对应 SIMD 特性时启用；1D Conv/ConvTranspose、2D Conv（im2col 面板隐式 GEMM；整幅面板装得下时乘积直接写 `y`，装不下才按位置分块并拷贝回，面板上限 16 MiB）与 matmul/gemm 建立在其上；matmul 在行块任务数少于线程数时按列带并行切分；2D ConvTranspose 按输出相位分解走稠密乘积；GRU 的输入投影走稠密乘积、时间递推走 `simd::gemv`（AVX-512/AVX2/标量）；average_pool 含 2x2/stride2 快路径；`par/` 为按行块分块的常驻工作线程池（`par_rows`/`par_parts`，块数按 `OVERCOMMIT`=3 超额分派给共享队列，使算力更强的大核多拿块；提交线程在自己这次提交未完成时也从同一队列取任务，队列空时才等完成条件变量；`par_parts` 的分区阈值 `PAR_MIN_ELEMS`=1<<19，以下留在单线程；线程数首次查询后缓存在 `OnceLock`）；`scratch` 为每线程复用的 conv 面板与输出暂存缓冲；`simd/` 提供 runtime 分派的逐元素 SIMD 与 `gemv`；`elem/` 广播按维合并后向量化、末尾连续轴归约向量化 |
| `irvc-vulkan` | Vulkan compute 后端：20 个 GLSL 计算着色器（conv/convtranspose/gemm 为 64x64 共享内存分块隐式 GEMM；pad/slice/transpose/copy/gather 为设备数据搬运算子，Concat 用 copy 逐输入写入同一输出缓冲、Gather 索引以 u32 词存入普通设备槽；cmp/select/cumsum 为比较/选择/前缀和；其余 1-D 逐元素类；参数走 push constant），共享设备态（设备/布局/管线缓存/每 shader 管线/分片设备张量槽表 + 引用计数/`vk::PipelineCache`/原子 `VkStats`）与每 compute 队列一个执行上下文（队列/命令缓冲/栅栏/描述符池/本地管线表/本地缓冲池（批量刷新后回收复用）/批次状态），调用线程轮转绑定一个上下文（超过上下文数时共享，靠该上下文的互斥串行化）；GRU 序列递推按 GPU 工作量预算切块（`GRU_DISPATCH_WORK`=64M 元素，RMVPE seq=2272 时 136 步/块、17 块）且每块单独提交并等待（含 GRU 的批次只有该块，隐藏态经 `y` 上一帧在块间传递）；`Backend` 宿主包装与 `DeviceExec` 设备路径 |
| `irvc-graph` | ONNX 图加载与执行（宿主算子 + 后端重算子）、张量放置（`Host`/`Device`，权重跨 run 驻留缓存，宿主计算的小常量（≤4096 个 F32 元素）按值缓存跨 run 复用（feed 不缓存），元数据算子 `Identity`/`Shape`/`Cast`/`Reshape`/`Unsqueeze`/`Squeeze` 走视图不搬运；数据搬运算子 `Pad`(constant)/`Slice`/`Transpose`/`Concat`/`Gather`/`Split` 在设备路径按张量放置路由到设备实现，形状计划与宿主共用 `host_ops` 校验；`BatchNormalization`/`Equal`/`Less`/`Greater`/`Where`/`CumSum` 在 F32 且形状在设备限制内时路由到设备，`ReduceMean`/`ReduceSum` 要求设备输入）、每节点计时；宿主 Expand/ConstantOfShape/ScatterND/Range/Cast 走直接循环与连续块拷贝 |
| `irvc-pipeline` | 离线管线（WAV、重采样、16 kHz 高通 `audio::highpass_16k`、padding、mel、F0 解码/量化/中值滤波/autotune/proposed_pitch、Faiss IWFl 索引、谱门限降噪 `denoise`、效果链 `post_fx`、输出编码 `export`（WAV/FLAC/MP3）、参数/模型元数据）；TOML 配置（`config/mod.rs` + `keys.rs` + `validate.rs`，不再读 JSON）；进程级产物缓存（`pipeline/cache.rs`：图/index/meta/mel basis，键 canonical+len+mtime，FIFO 容量 8/2/8/4）；resample 相位权值表（按采样率对缓存，每表行上限 4096，LRU）；mel 的 FFT/Hann 与 f0 的 cents 映射一次构建；index 检索走 `irvc_cpu::par::par_chunks`；前端两阶段并行与否由 `StageBackends::front_parallel` 决定（两个都是 Vulkan 后端时顺序执行，其余并行）；`HopPipeline::run` 跨 hop 重叠调度（front 前置线程 + generator 主线程，有界队列） |
| `irvc-cli` | `irvc-v2` 二进制（convert/bench）；`--config <toml>`（默认 `irvc-v2.toml`）；`bench` 的阶段图经 `cached_graph(path, 42)` 与流水线共用缓存 |

## 决策

- 选 Rust；不引入 ONNX Runtime / wgpu / IREE / OpenVINO；自有 ONNX protobuf 解析、图执行与 CPU/Vulkan 内核。
- 重计算算子（Conv/ConvTranspose/MatMul/Gemm/LayerNorm/Softmax/InstanceNorm/AveragePool/GRU/Unary/Binary/Reduce/Resize，以及 F32 且 rank ≤ 6、元素数 > 0 时的 Equal/Less/Greater/Where/CumSum/BatchNormalization）与数据搬运算子（Pad 的 constant 模式、Slice、Transpose、Concat、Gather、Split）按节点路由到所选后端；数据搬运算子在 F32 数据、rank ≤ 6、输出元素数 > 0 且参数可在宿主取得时在设备执行（结果与宿主实现逐位一致），否则仍在宿主执行；`ReduceMean`/`ReduceSum` 只接设备输入，宿主产出的常量链留在宿主。形状/元数据算子（Shape/Reshape/Unsqueeze/Squeeze 走视图；Cast/Expand/ConstantOfShape/ScatterND/Range/Random 等）在宿主执行，`Cast`（to=F32）与 `RandomNormalLike` 只读形状或走视图。后端实现 `DeviceExec` 时，图执行器把重计算算子的输入/输出留在设备上（图输入每 run 上传、权重跨 run 缓存、图输出一次性下载），宿主算子边界按需显式下载/上传；无 `DeviceExec` 的后端（`CpuBackend`）保持宿主张量路径。
- Vulkan 设备缓冲选 `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED` 内存类型（实测读回 16-20 GB/s，未缓存型仅 0.2 GB/s），着色器参数用 push constant（≤32 个 u32），同一批内多次派发共享一个命令缓冲；每个派发只在它与未加栅栏的先前派发共享缓冲区（读被写、写被读、写被写）时插入一次 shader-write 屏障，宿主访问点（下载/上传/批满）刷新等待栅栏。每批最多录制 `BATCH_DISPATCHES`=64 次派发即提交（描述符池仍按 `MAX_SETS`=1024 分配），适用于普通算子：其单次派发 GPU 时间由网格大小决定（长输入实测最重 190 ms，整批 ≤0.94 s，在 ~2 s 驱动看门狗内）。单次派发 GPU 时间由数据长度决定的 shader 不靠这个计数封顶：GRU 的序列递推按权重元素工作量预算切块（`GRU_DISPATCH_WORK`=64M，RMVPE seq=2272 时为 136 步/块、17 块、单块 ~72 ms），每块前后冲刷、单独成批；`--backend vulkan` 下 ContentVec 与 RMVPE 两个前端阶段顺序提交（同设备两队列分时会拉长在途批次墙钟），其余组合保持并行。执行上下文数取所选 compute 队列家族的队列数（上限 4）；持有张量句柄的 slot 在共享槽表里，任何上下文的队列都能使用同一缓冲。
- 设备路径的激活折叠：`Conv` 的唯一消费者是 `Relu`/`LeakyRelu`（该激活的输入就是 conv 输出、且不是图输出）时，激活记入 `ConvAttr::epilogue`，由 conv 内核在写回输出时施加（Vulkan conv shader 按 push constant 的 epilogue 码与 alpha 应用；CPU conv 收到非空 epilogue 显式返回错误），该激活节点改为把输入值直接移交给自己的输出，不产生派发。折叠只在后端有设备内存时启用：宿主侧激活本身就是对已完成缓冲区的一趟并行遍历，折叠没有收益。generator T=34 因此少 42 次派发、42 道屏障（718→676 派发）。
- `Graph::run` 每次运行重置图内 RNG 状态，保证重复运行确定性。
- 配置只描述推理（不训练）：唯一入口是 TOML（`irvc-v2.toml`），不再读取 JSON；默认值：`highpass=true`、其余新参数关闭。
- 目标设备：AMD Ryzen AI 9 HX 370（AVX-512）+ Radeon 890M（Vulkan RADV）。CPU 为大小核异构：cpu0-3 大核（最高 5.16 GHz）、cpu4-11 小核（最高 3.29 GHz，算力约大核一半）；12 逻辑 CPU 内无 SMT 兄弟（SMT 兄弟在 12-23）。

## 未决

- 实时性能门禁（`bench --scenario realtime`，预算每 hop）：阶段口径 `cpu`、`hybrid`、`vulkan` 与跨 hop 流水线口径的记录数值见「现状」性能段；`cpu` 两口径在门禁内，`hybrid` 阶段口径末次五次运行全过，`hybrid` 流水线口径与 `vulkan` 两口径仍超。
  - `hybrid` 实测（`taskset -c 0-11`，release，多次运行）：阶段 hop 82.3–91.0 ms（门禁 ≤90，五次运行 82.7/89.9/87.0/82.3/85.9 均通过）、流水线 hop 49.6–80.7 ms（门禁 ≤50，临界）。流水线 hop 由 CPU 前端墙钟决定：contentvec 33.8–37.1 ms、rmvpe 40.1–55.5 ms，同进程并发（共用一个 12 线程池）时各自变慢合计 ~50–80 ms；generator（Vulkan 50.0–78.0 ms）被前端盖住。把 contentvec（169–184 ms）或 rmvpe（82–92 ms）搬到 GPU 都更慢，故现有分工（前端 CPU + Generator Vulkan）里前端 CPU 是短板。
  - 候选（按估计收益上限排序）：
    1. 前端提交开销：`par::threads()` 已缓存（首次查询后存 `OnceLock`，去掉每次提交里的两次 `available_parallelism` 查询，约 26 µs/次，contentvec 38.5→26.8 ms、rmvpe 40.2→24.5 ms，min 口径）；剩余是线程池唤醒延迟本身（<50 µs 的短提交上限 ~10.5 ms/跳），未实施：减少提交次数或降低单次唤醒成本。
    2. Vulkan generator 每轮 676 次 dispatch（激活折叠后）、547 道屏障，conv 是主要 GPU 时间（`conv` shader 内层已用 vec4 shared 加载，T=34 的 conv 吞吐 557–1286 GFLOP/s）；conv 网格受 workgroup 数限制（1 组 19 GFLOP/s、8 组 471、64 组 899），generator 多是 T=34 小通道只有 1–8 组；更大瓦片（`TM=64/TN=128`、`TM=32/TN=128`）已试并回退，剩余方向是缩小 64×64 瓦片。
    3. 逐元素链未融合（generator 130 对、rmvpe 57 对）。
    4. `Tensor` 的 `Reshape`/`Unsqueeze`/`Squeeze` 仍复制数据（contentvec Reshape ~0.8 ms）；消除需共享存储视图，属架构级改动。
- 已试且不成立的方向（均经 A/B 实测后回退，不重做）：同图 CPU/GPU 数据并行切分；原子游标线程池（contentvec 36.9 → 111 ms）；前端两阶段顺序执行（流水线 hop 85.7 → 116.2 ms）；直接 3×3 卷积（无差异）；线程数调优（流水线 hop 不降）；线程池 lane 分区（并发 65.7 → 64.4 ms，`pipe_hop_ms` 83.0 → 86.5）；worker 数改为 `threads()-1`（无差异）；matmul 列带加宽（无差异）；Vulkan conv 更大瓦片（`TM=64/TN=128` 与 `TM=32/TN=128` 变体在 5 个形状上耗时全为基线的 1.06–1.29 倍）；线程池 `notify_one` 逐任务唤醒（与 `notify_all` 无显著差异）。
- 实时链路（里程碑 2）尚未开始；`HopPipeline::run` 为其调度骨架。
