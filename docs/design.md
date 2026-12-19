# 设计：Iridium-RVC-v2 离线管线与计算后端

> 对应规格：`docs/spec.md`（已确认，2026-12-18）

## 流程

### 离线转换（里程碑 1）
```
WAV (任意采样率)
  │ resample → tgt_sr
  ▼
audio_40k [N]
  ├──► (CPU) reflect_pad(3s) → DC block → resample 16k → reflect_pad(3s 16k)
  │        → ContentVec ONNX 图 → feats_raw[T16, 768] → repeat×2 → feats[T, 768]
  │        → (可选) Faiss index blend(index_rate) → feats_blended
  │
  ├──► (CPU) reflect_pad(3s) → RMVPE mel (HTK 128, 16k, n_fft 1024) → RMVPE ONNX 图
  │        → salience decode → median_filter(filter_radius) → semitone shift
  │        → align → pitch(i64 1..255), pitchf(f32)
  │
  ▼ feats_blended + pitch + pitchf + rnd(seed 或夹具) + ds=0
(GPU/CPU) Generator ONNX 图 → audio_padded[N + 2*pad]
  │ trim pad → [N]
  │ RMS mix (rms_mix_rate) → peak normalize (/ (max/0.99) if >1)
  ▼
WAV (tgt_sr)
```

混合后端装配：
- `cpu`：三张图全部在 `CpuBackend` 执行。
- `hybrid` / `auto`：ContentVec + RMVPE + 音频前后处理在 CPU 线程；Generator 图交给 `VulkanBackend`，与 CPU 阶段的后续计算重叠（离线单窗：features/pitch 完成后 generator 在 GPU 执行；实时里程碑中 ContentVec/RMVPE 与上一窗 Generator 并行）。
- `vulkan`：三张图全部要求 Vulkan；CPU-only 算子（shape 元数据类）允许在宿主执行，重计算算子（Conv/ConvTranspose/MatMul/Gemm/Softmax/LayerNorm/激活/元素级）必须在 Vulkan 执行，否则报错。

### 执行模型
- `irvc-graph` 从 `.onnx` 读入节点图与 initializer，按拓扑顺序执行节点。
- 张量有放置位置：`Host` 或 `Device(Vulkan)`。节点按算子表选择执行设备：
  - 重计算算子：只在目标后端的设备执行（`cpu` 时 Host；`vulkan`/`hybrid` 时 Device）；
  - 数据搬运算子（Pad 的 constant 模式 / Slice / Transpose / Concat / Gather）：输入数据为 F32、rank ≤ `DEVICE_MAX_RANK`（6）、输出元素数 > 0 且参数可在宿主取得时在设备执行，否则交宿主实现；两条路径共享 `host_ops/plan.rs` 的形状计划与校验，结果逐位一致；
  - 元数据/形状类算子（Shape/Reshape/Unsqueeze/Squeeze/Cast/Expand/ConstantOfShape/ScatterND/Range/Random 等，张量小）：宿主执行，需要时下载/上传；`Shape`/`Reshape`/`Unsqueeze`/`Squeeze` 与同 dtype 的 `Cast` 在设备张量上只换形状并保留缓冲；`Split` 在 F32 数据、rank ≤ 6、尺寸完整（sizes 输入或 `split` 属性或均分）时在设备执行（逐输出切片，与宿主结果逐位相同）；`Equal`/`Less`/`Greater`、`Where`、`CumSum` 在 F32 且 rank ≤ 6、元素数 > 0 时在设备执行（双值比较/选择/前缀和，`Where` 要求 cond 为设备张量）；`BatchNormalization`（单输出、参数为宿主 F32）在设备执行：首次把 `f = scale/sqrt(var+eps)`、`b = bias - mean*f` 算成派生权重缓存，之后以广播 Mul + Add 两次派发执行；
  - 节点需要的张量不在目标位置时自动搬运（显式 copy，不改变数值）。
- 每个图的输出回宿主供管线使用。
- 后端 trait 覆盖图里出现的重计算算子：`conv`（1D/2D）、`conv_transpose`（1D/2D）、`matmul`、`gemm`、`layer_norm`、`softmax`、`instance_norm`、`batch_norm`（折叠进 Conv 由图优化器预折叠，见下）、`average_pool`、`gru`、`resize`、以及逐元素/广播族：`add/sub/mul/div/neg/exp/pow/sqrt/erf/tanh/sigmoid/relu/leaky_relu/sin`、`pad/concat/slice/transpose/reshape/unsqueeze/gather/cast/scatter_nd/cumsum/random_uniform/random_normal_like`。
- 图优化（加载时一次性）：无。`ReduceMean`/`ReduceSum` 要求输入在设备上（宿主常量链留在宿主），`RandomNormalLike` 只读输入形状而不下载其数据；宿主常量为 0 个元素时仍返回错误。

### 性能与并行
- CPU kernel：AVX-512 优先（`is_x86_feature_detected!`），AVX2 与标量回退；多线程走常驻工作线程池（`par/pool.rs`，`OnceLock` 首次使用时创建，调用方按行块提交、阻塞等完成并把任务 panic 回抛；工作线程内的嵌套切分内联执行）；线程数首次查询后缓存在 `OnceLock`（`par::threads()`）。`par::task_rows` 决定每任务行数。
- 关键 kernel：共享微瓦片核（`kernels/`）：一次 kernel 计算 `C[r,j] += Σ_{g,t} A[r,g,t]*B[g,t,j]`，A/B 的行、组、抽头、列步长由调用方给出，输出按 8x32（AVX-512）或 4x16（AVX2）分块，标量层作为参考实现；`tile()` 校验步长跨度并把失败沿返回值上抛。另有两个行主序专用微瓦片：`kernels::wide`（AVX-512 2x128，每步读 512 B 连续 B 条带）与 `kernels::narrow`（AVX2+FMA 8x8，累加器保持在 ymm 寄存器内，`nr < 8` 走掩码尾列），各自先检查 CPU 特性再启用。
  - matmul/gemm：`gemm/product.rs` 按行块并行调用微瓦片；`gemm_transpose` 通过步长（不做整矩阵转置）；`[batch,1,k] x [k,n]` 广播单行批量折叠成一次稠密乘积，其余批量在批维并行。`product` 的分派优先 `gemm::narrow`（行主序、`n ≤ 8`、`k ≥ 64`，按 8 行块并行），其次 `gemm::skinny`（行主序、`m ≤ 56`、`n ≥ 768`、`k ≥ 512`、默认列带不足 128 列，按 128 列带与固定顺序 K 分块算部分和再按块序归约），否则走默认的行块/列带切分。
  - conv1d：`conv/conv1d.rs` 把输出列拆成整宽内部块（直接在输入上按 dil/stride 取窗，无 im2col）与边缘面板（每 (batch,group) 打包一次的 im2col 行）。
  - conv_transpose1d：`conv/conv_transpose1d.rs` + `conv/deconv1d.rs`（抽头/输入相位数据打包）+ `conv/deconv_run.rs` 按 `l mod stride` 分解输出相位，抽头权重打包一次、输入零填充一次，逐相位用微瓦片并把结果交织写回输出。
  - conv2d：`conv/conv2d.rs` + `conv/conv2d_panel.rs` 把每个 (batch,group) 的输出位置按 4M 元素上限分块打包 `K x chunk` 隐式 GEMM 面板（`K = cin_g*kh*kw`），权重行与面板交给微瓦片，按通道块并行写入互不重叠的连续输出行；有 bias 时先填列再 `beta=1`。
  - gru：`gru.rs` + `gru/step.rs` 把 `X W^T + b` 组织为一次稠密乘积（layout 1 先按 (t,batch) 重排输入行），时间递推的 `R · h` 走 `simd::gemv`（AVX-512/AVX2/标量三层，按行主序一次特性分派）；`linear_before_reset=false` 时为 `R_h · (r⊙h)` 单独一次 GEMV。
  - average_pool：`norm.rs` 的 `pool2x2` 快路径（kh=kw=sh=sw=2、pads 全 0，常数除数 4）与 `pool_general`（按 oh 预判有效输入行，分母只计有效元素）。
  - 2D ConvTranspose、LayerNorm、Softmax、元素级、resize：保持原直接实现。
- Vulkan kernel：SPIR-V 由 `glslc` 在 `build.rs` 预编译嵌入（`include_bytes!`）；每个 shader 用 push constant（≤32 个 u32）传形状参数；conv / convtranspose / gemm 为共享内存分块隐式 GEMM（每工作组 64 通道 × 64 空间位置，16×16 线程，每线程 4×4 寄存器块，TK=16，共享缓存 65 步长填充）；pad/slice/transpose/copy/gather 是 1-D 数据搬运算符（pad/slice/transpose 限 rank ≤ 6，逐维形状、步长与偏移进 push constant；copy 负责 Concat 的逐输入块写入；gather 按 u32 词索引缓冲定位）；matmul 与 gemm 共用同一个批量 GEMM shader；其余 shader（逐元素/norm/池化/resize/gru）为 1-D 线程映射。
- Vulkan 缓冲与同步：`vulkan` 后端按 compute 队列家族（取队列数最多者，上限 4）建立 `VkPool`：共享设备态 `Shared`（`ash::Device`/instance/entry、设备名与内存属性、设备限制、描述符布局、管线布局、`vk::PipelineCache`、每 shader 共享管线表、16 分片设备张量槽表 + 原子 id、dummy 缓冲、owner id、原子 `VkStats`）与每队列一个执行上下文 `VkCtx`（队列、命令池/命令缓冲、栅栏、描述符池、本地管线表、本地缓冲池、批次状态、`pending_free`）。调用线程首次使用时在 thread-local 里按轮转绑定一个上下文（按 owner id 区分不同后端），之后每次设备操作只锁该上下文。设备张量句柄带 owner/id/shape 与引用计数（槽表共享，句柄可由任一线程的上下文使用）；缓冲来自本上下文的最适配池（批量刷新后回收复用），释放的缓冲在其批次打开期间进 `pending_free`、栅栏等待后回到本地池；管线按上下文本地缓存，首次构建 shader 管线时在共享管线表的锁内构建（`vk::PipelineCache` 要求宿主访问互斥），命中路径不再取共享锁。同一批内多派发录进该上下文的命令缓冲并插入 shader-write 屏障，宿主访问点（下载/上传）与批满（1024 个描述符集或 64 次派发溢出）时提交并等待该上下文的栅栏。GRU 的序列递推按 GPU 工作量预算切块（每步权重元素 `3*hidden*(input+hidden)` 累计不超 `GRU_DISPATCH_WORK`=64M），每块前后冲刷、单独成批，隐藏态经上一帧的 `y` 在块间传递（正向 `start_step-1`、反向 `seq-start_step`），尾块写 `y_h`。内存类型优先 `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`（读回 16-20 GB/s）。`Concat` 先分配输出槽再用 copy shader 逐输入写入同一缓冲（`launch_into`）；`Gather` 把归一化索引以 u32 词写入普通设备槽（每槽元素 4 字节，只由 gather shader 读取，随句柄释放）；`VkStats::uploads` 计入这些索引槽写入。
- 图内放置：后端实现 `DeviceExec` 时，图执行器把重计算算子与数据搬运算子的输入/输出留在设备上（图输入每 run 上传一次（不缓存）、initializer 跨 run 缓存、宿主计算的小常量按值缓存跨 run（≤4096 个 F32 元素，仅 bits 相同才复用）、图输出一次性下载），宿主算子边界按需显式搬运；`Identity`/`Shape`/`Cast`/`Reshape`/`Unsqueeze`/`Squeeze` 在设备张量上用视图句柄完成，不搬运数据。
- 阶段并行：`hybrid` 下 ContentVec 与 RMVPE 用两线程并行（输入互不依赖），Generator 用 Vulkan 执行。`--backend vulkan` 下两个前端阶段都是 Vulkan 后端时不并发（同一设备两个队列分时会拉长在途批次），由 `StageBackends::front_parallel` 一个判定点决定，离线 `convert` 与 `HopPipeline` 共用。

## 模块与内部数据

| crate | 职责 |
|---|---|
| `irvc-core` | `DType`、`Tensor`（shape + Vec<数据>，`Host` 放置）、`Error` |
| `irvc-onnx` | 最小 protobuf wire 解析 → `ModelProto/GraphProto/NodeProto/TensorProto/AttributeProto`；initializer 加载为 `Tensor`；不依赖外部 protobuf 库 |
| `irvc-backend` | `Backend` trait（算子签名、`device_exec()` 默认 `None`）、`DeviceExec` trait（21 个设备算子，含 `compare`/`select`/`cumsum`）+ `DevTensor` 句柄 + `PadSpec`/`SliceSpec`、`DEVICE_MAX_RANK`、`BackendKind` |
| `irvc-cpu` | `CpuBackend`：AVX-512/AVX2/标量 kernel + 线程池 |
| `irvc-vulkan` | `VulkanBackend`：ash 绑定、SPIR-V shader（20 个：17 个主算子 + `cmp`/`select`/`cumsum`）、共享设备态（`vk/shared.rs`：设备、布局、管线缓存、每 shader 管线表、分片设备张量槽表 + 引用计数、原子 `VkStats`）、每队列执行上下文（`vk/context.rs` + `vk/mod.rs` 的 `VkCtx`/`VkPool`：队列、命令缓冲、栅栏、描述符池、本地管线表、本地缓冲池、批次状态）、线程轮转分配上下文、`Backend` 宿主包装 + `DeviceExec` 设备路径 |
| `irvc-graph` | `Graph::from_onnx`、`Graph::run(feeds, backend)`；宿主算子实现；张量放置（`Host`/`Device`，`device/`：`value.rs` 值与来源解析、`ctx.rs` 设备上下文与权重/临时句柄缓存、`kernel.rs` 内核调度、`ops.rs` 放置规则与设备计划；`device_data.rs`：数据搬运算子的设备计划与执行，`host_ops/plan.rs`：宿主与设备共用的形状计划与校验）；`graph_run.rs` 运行循环/活性/输出收集与 `graph_host.rs` 宿主物化；`exec/` 按算子族分派（`meta`/`data`/`select`/`random`/`kernel`）；BN 折叠 |
| `irvc-pipeline` | 音频（WAV 读写、重采样、反射填充、DC 阻断）、ContentVec/RMVPE/Generator 阶段封装、mel、F0 解码、中值滤波、Faiss IVFFlat 读取与检索、RMS/峰值后处理、参数与模型元数据读取 |
| `irvc-cli` | `irvc-v2` 二进制：`convert`、`bench` |

关键内部数据：
- `Tensor { shape: Vec<usize>, dtype: DType, data: TensorData }`，`DType` ∈ {F32, I64, I32, Bool, U8}。
- `Params`（离线参数）：`pitch, index_rate, protect, rms_mix_rate, filter_radius, rnd_seed` 等全部字段，默认来自仓根 `irvc-v2.toml`（唯一配置文件，TOML），可被 CLI 覆盖。
- `ModelMeta`：读 `model.toml`（`sample_rate`, `feature_dim`, `f0_method`, `index_path` 等，手写最小 TOML 解析）。
- 线性索引：解析 Faiss `IwFl` 文件（fourcc, d, nlist, quantizer flat, invlists, ids）。检索时把全部向量重建为连续 `f32[n][768]`（137494×768 ≈ 422 MB），用 f32 内积距离实现的 L2 搜索（top_k=8）在 CPU 多线程扫描；与参考 `apply_index` 语义一致（`1/(d²+1e-8)` 加权，索引行尾复用 skip）。
- 权重来源：三个 `.onnx` 的 initializer；只有 `model.toml` 中的模型名/采样率等是外部元数据。

## 批次

| 批次 | 内容 | 红测试落点 |
|---|---|---|
| B0 | 文档（规格/设计/纲要）+ workspace 骨架 + `irvc-core` + `irvc-onnx` | ONNX 解析测试：三模型节点/initializer 计数，`linxi.generator_io` 一致 |
| B1 | `irvc-graph` + `irvc-cpu`（核心算子：conv1d/2d、convtranspose、matmul/gemm、点面、shape 族） | 阶段一致性：ContentVec 输出 vs `feats_raw.npy`；RMVPE salience/解码 vs golden pitchf；Generator 输出 vs `out_pre_rms.npy` |
| B2 | `irvc-pipeline` 离线全链 + Faiss 检索 + WAV/重采样/mel/F0 解码/后处理 + `irvc-cli convert` | 全链 golden B1（cpu）：`max_abs_diff<0.05`, `SNR>=20`, `r>=0.98`；输出长度不变量；cpu bitwise 确定性 |
| B3 | `irvc-vulkan` 生成器后端（conv1d/convtranspose1d/matmul/点面/激活/softmax）+ 混合装配 | generator vs `out_pre_rms.npy`（vulkan）；全链 B1（vulkan/hybrid）；无设备/不支持算子报错不静默 |
| B4 | `bench` 命令、性能门禁、审计、纲要更新 | 性能门禁：cpu RTF≤0.50、hybrid≤0.25、vulkan T=600≤800ms、hybrid T=34≤30ms |

## 条款与红测试落点

| 规格条款 | 测试 |
|---|---|
| 输出长度、采样率与输入一致 | `offline_length_matches_input` |
| ContentVec 与 golden 一致 | `stage_contentvec_parity`（ignored，需模型） |
| RMVPE mel+decode 与 golden 一致 | `stage_rmvpe_parity`（ignored） |
| Generator 与 golden 一致 | `stage_generator_parity`（ignored） |
| 离线全链 cpu B1 | `offline_v1_cpu_golden_b1`（ignored） |
| 离线全链 hybrid/vulkan B1 | `offline_v2_hybrid_golden_b1`, `offline_v3_vulkan_golden_b1`（ignored） |
| cpu 确定性 | `offline_cpu_deterministic`（ignored） |
| 后端不可用/缺模型/维度不符报错 | `errors_are_explicit`（单测，不需模型） |
| 性能门禁 | `bench` CLI 输出 + 报告数值 |
| 核心边界：无 ONNX Runtime / 无 wgpu 依赖 | `cargo tree` 检查 + 报告 |

## 性能工程（2026-12-18，四线）

### 落地状态

| 线 | 状态 | 落地内容 |
|---|---|---|
| A 跨 hop 流水线 | 已落地 | `irvc-pipeline/src/pipeline/hop.rs`（`HopPipeline::run`）：front 工作线程 + generator 调用线程，有界队列深度 2；`stages::run_features/run_f0` 增加 `pad_seconds` 参数（离线 3 s，hop 0）；`bench --scenario realtime` 输出 `pipeline` 行 |
| B CPU 权重流式内核 | 部分落地 | `gemm/product.rs`：行任务数不足线程数时按列带并行切分（`product_cols`/`tile_cols`/`col_band`）；`gemm/skinny.rs` + `kernels/wide.rs`（瘦长乘积 128 列宽带、512 B 连续 B 条带、固定顺序 K 分块归约）；`gemm/narrow.rs` + `kernels/narrow.rs`（窄列乘积 8x8 AVX2 瓦片）；`conv/conv2d.rs` 走共享 `dense_product`；2D ConvTranspose 按输出相位分解（`deconv2d.rs` + `deconv2d_job.rs`）；1D conv 未改 |
| C Vulkan 批次与宿主边界 | 部分落地 | `vk/mod.rs`：`MAX_SETS` 64→1024（描述符池同扩）；`device_data/split.rs`：`Split` 走设备逐输出切片（尺寸取 sizes 输入，次 `split` 属性，再三等分；校验输出个数与尺寸和）；`device/select.rs` + `ops_math/select.rs`：`Equal`/`Less`/`Greater`、`Where`、`CumSum` 走设备；`device/kernel.rs`：`BatchNormalization` 走设备（缓存仿射系数 + 广播 Mul/Add）；`ReduceMean`/`ReduceSum` 要求设备输入；`RandomNormalLike` 只读形状不下载；宿主常量按值缓存跨 run（≤4096 F32 元素，feed 不缓存）；仍为宿主节点：`ConstantOfShape`、`ScatterND`、`Range`、`Cast`（非 F32）、`Expand`；每派发一屏障未改 |
| D 同图 CPU/GPU 并行 | 不启用 | 已实测并回退：按输出通道 70/30 切一次 1-D Conv，T=34/170/340 从 65.1/181.0/335.4 ms 变为 89.3/296.1/561.2 ms（数值一致但全为负收益）；见 `docs/spec.md` 的未启用条款 |

### 模块与内部数据

| 路径 | 内容 |
|---|---|
| `irvc-pipeline/src/pipeline/hop.rs` | `HopPipeline`、`HopResult`、front/generator 调度与有界队列 |
| `irvc-cli/src/bench.rs` `bench/args.rs` | `--config`、`stage_budget`/`pipeline_budget`、`pipeline` 行 |
| `irvc-cpu/src/gemm/{product,skinny,narrow}.rs` `kernels/{wide,narrow}.rs` `conv/conv2d.rs` `conv/deconv2d*.rs` | 列带并行切分、128 列宽带瘦长乘积、窄列 8x8 乘积、相位分解反卷积 |
| `irvc-vulkan/src/vk/mod.rs` | `MAX_SETS` 1024 |
| `irvc-graph/src/device_data/{mod,split}.rs` | 设备 `Split` 计划与执行 |

### 条款与红测试落点

| 规格条款 | 测试 |
|---|---|
| 跨 hop 流水线 bitwise 一致 + 重叠 | `irvc-pipeline/tests/hop_pipeline.rs`（ignored，需模型） |
| 阶段错误传播 | 同上（`HopPipeline::run` 返回 `Err`，不产出部分结果） |
| 2D ConvTranspose parity | `irvc-cpu/tests/conv_transpose2d_parity.rs` |
| 列带并行切分覆盖 | `irvc-cpu/tests/gemm_parity.rs` / `conv2d_parity.rs` |
| 宽瓦片/窄瓦片 parity 与确定性 | `irvc-cpu/src/kernels/wide_tests.rs`、`narrow_tests.rs`、`irvc-cpu/tests/gemm_parity.rs`（`skinny_*` / `narrow_*`） |
| 设备 `Split` 驻留与 parity | `irvc-vulkan/tests/dataops_graph*.rs`、`residency*.rs` |
| 性能门禁 | `bench --scenario realtime` 输出 |

### 不改动的实现

- `docs/spec.md` 质量阈值（B1）与 `pitchf` 容差。
- golden fixtures。
- `irvc-onnx` 解析器。

## 进程内产物缓存与派生表复用（2026-12-19）

### 流程

1. `OfflinePipeline::load` 经 `pipeline::cache` 取产物：先读 `model_dir/model.toml`，再按配置覆盖（`params.model_path` 非空覆盖生成器 ONNX 路径、`params.index_path` 非空覆盖索引路径，相对路径相对 `model_dir`，空串沿用 `model.toml`）；对每个输入文件取 `Stamp { path（canonical）, len, mtime 纳秒 }`，图另加 `rng_seed` 组成键；命中直接返回 `Arc`；未命中在锁外加载再插入。四类缓存各自有容量常量（图 8、index 2、模型元数据 8、mel basis 4），超出按插入顺序淘汰最旧项；锁只包住表操作，不包文件 IO 与解析。
2. `OfflinePipeline` 的 `contentvec`/`rmvpe`/`generator` 改为 `Arc<Graph>`，`mel_basis` 为 `Arc<Vec<f32>>`，`index` 为 `Option<Arc<IvfFlatIndex>>`，`meta` 仍按值保存（经缓存取得后克隆）。缓存 `Arc<Graph>` 即同时复用图内的设备常驻权重与小型常量缓存。
3. `bench` 的三次阶段加载改为同一个 `cached_graph(path, 42)`；`bench_pipeline` 的 `OfflinePipeline::load` 走同一缓存，`--config` 种子为 42 时三次阶段加载与流水线加载共用同一批 Graph 实例（同一次 bench 三张图只读一遍）。
4. `clear_caches()` 清空四类产物缓存、resample 表，并调用 `irvc_cpu::conv::clear_pack_cache()`。测试用它隔离状态，长驻进程可用它释放内存。
5. resample：每次调用先按原算式收集输出样本的分数相位（`frac.to_bits()`），锁住 `(in_sr, out_sr)` 的表按需补算缺失相位行（权值向量与归一化和），解锁后按原循环顺序累加输出；表按采样率对缓存，最多 8 对，超出淘汰最旧；每张表的相位行也有上限 `MAX_PHASE_ROWS`=4096，超出按最近最少使用（LRU）淘汰最久未用的行（重新遇到时重算，结果不变），命中时刷新该行的时间戳；`cached_phase_builds` 观测每表累计构建次数。
6. deconv 打包：`deconv1d::pack_weights` 与 `deconv2d_weight::phase_weights`（从 `deconv2d_job` 拆出的打包路径，由 `Job::run` 调用）改为经 `irvc_cpu::conv::pack_cache::get_or_pack` 取打包权重（`Arc<Vec<f32>>`），几何参数入键（2D 键含两轴各自的 tap 数与分轴 tag；轴拆分不同即不同键）；结果切片按原顺序喂给 `dense_product`（或 1D 的 `run_batch`）。
7. STFT / F0 常量：`mel::log_mel` 用进程级 `OnceLock` 的 `Fft`（FFT_SIZE）与 Hann 窗；`f0::decode_f0` 用 `OnceLock` 的 cents 映射切片。
8. `IvfFlatIndex::search` 用 `irvc_cpu::par::par_chunks` 并行：每行 `search_one` 的结果先写到 `Vec<Vec<(f32, i64)>>` 的对应槽，再顺序摊平到 `dist`/`ids`（与串行顺序一致）。

### 模块与内部数据

| 路径 | 内容 |
|---|---|
| `irvc-pipeline/src/pipeline/cache.rs`（新） | `Stamp`、`Table<K, V>`（FIFO 表）、`cached_graph/cached_index/cached_meta/cached_basis`、`clear`；容量常量 `MAX_GRAPHS=8`/`MAX_INDEXES=2`/`MAX_METAS=8`/`MAX_BASES=4`；`Stamp::of` 取不到键时报 `Error::Io`（不静默绕过缓存） |
| `irvc-pipeline/src/pipeline/{load,mod,stages}.rs` | `load` 走缓存；`OfflinePipeline` 字段改 `Arc`；`stages` 适配 `Arc` 解引用 |
| `irvc-pipeline/src/resample.rs` | `ResampleTable { half, fc, window, rows: Mutex<Rows> }`、`Rows { map: HashMap<u64, Entry>, tick: u64, builds: usize }`（`Entry { row: Arc<Row>, tick: u64 }`）、`Row { w: Vec<f64>, wsum: f64 }`；`static TABLES: OnceLock<Mutex<Vec<((u32,u32), Arc<ResampleTable>)>>>`，上限 8 对；每表行数上限 `MAX_PHASE_ROWS`=4096，LRU 淘汰（命中刷新 tick，超限时淘汰 tick 最小者）；`cached_phase_rows`/`cached_phase_builds`/`cached_pair_count` 供观测 |
| `irvc-pipeline/src/mel.rs` | `OnceLock<Fft>` 与 `OnceLock<Vec<f32>>`（Hann） |
| `irvc-pipeline/src/f0.rs` | `OnceLock<Vec<f32>>`（cents 映射），`cents_mapping()` 返回拷贝，`decode_f0` 用静态切片 |
| `irvc-pipeline/src/index/search.rs` | `search` 改用 `par::par_chunks`，不再 `thread::scope` |
| `irvc-cpu/src/conv/pack_cache.rs`（新） | `PackKey { ptr: usize, len: usize, kind: u8, dims: [usize; 10] }`、条目 `{key, src: Vec<f32>, packed: Arc<Vec<f32>>}`、`get_or_pack(key, src, build)`、`stats()`、`clear()`；上限 32 条且源副本浮点总数上限 `MAX_SOURCE_FLOATS`=8Mi，FIFO 淘汰 |
| `irvc-cpu/src/conv/{deconv1d,deconv2d_weight,deconv2d_job}.rs` | 打包经 `pack_cache`（2D 从 `deconv2d_job.rs` 拆出 `deconv2d_weight.rs`），键含几何参数（1D：`cin_pg/cout_g/k/group`；2D：`gi/ph/pw/cout_g/cin_pg/kh/kw/taps_h.len()/taps_w.len()/分轴 tag`） |
| `irvc-cpu/src/par/{mod,pool}.rs` | `par_chunks<T: Send>(out, f)`：`TaskArgs` 指针改为字节指针 + 泛型 trampoline，复用现有池与 `OVERCOMMIT` 分块 |
| `irvc-cli/src/bench.rs` | 三次 `Graph::from_file` → `cached_graph(path, 42)` |

打包缓存键的安全性：`ptr` 只作桶定位提示；命中要求 `kind`/`dims`/长度相等且 `src` 与条目内保存的源权重复本逐位相等，因此地址被复用也不会错配；条目持有源副本，权值变化时未命中并重建。

### 批次

1. 批次 1：A 侧产物缓存（`cache.rs`、`OfflinePipeline` 字段 Arc、`bench` 复用、`clear_caches`）+ 缓存单测。
2. 批次 2：resample 相位表 + 逐位一致测试。
3. 批次 3：deconv 打包缓存 + 逐位一致/变更失效测试。
4. 批次 4：mel/f0 常量表 + `par_chunks` 泛化与 index 检索复用 + 一致性测试。

每批红测试 → 实现 → `fmt`/`clippy`/`cargo test --release`；收尾跑全量 `--ignored` golden。

### 条款与红测试落点

| 规格条款 | 测试 |
|---|---|
| 同路径同戳重复加载复用同一对象 | `irvc-pipeline/tests/cache_tests.rs::graph_cache_reuses_loaded_object`（`Arc::ptr_eq`） |
| 文件变化后重新加载 | 同上 `graph_cache_reloads_after_file_change`（改内容/mtime 后内容为新值且对象不同） |
| 缓存容量有界 | 同上 `cache_evicts_oldest_beyond_capacity` |
| 缺失文件显式报错 | 同上 `missing_file_is_an_explicit_io_error`（`cached_graph`/`cached_meta`/`cached_basis` 均 `Error::Io`） |
| resample 相位表逐位一致 | `irvc-pipeline/tests/resample_cache.rs::phase_table_bitwise_matches_direct`（多组采样率与原公式对照，逐位相等） |
| resample 表复用（不随调用增长） | 同上 `table_rows_do_not_grow_after_repeat` |
| resample 相位行有界 | 同上 `phase_table_rows_are_bounded`（11025→40000、40000 样本产生 6505 个不同相位，行数保持 ≤ `MAX_PHASE_ROWS`） |
| deconv 打包逐位一致与权值变更 | `irvc-cpu/tests/pack_cache.rs::packed_weights_bitwise_stable` + `changed_weight_rebuilds` |
| 2D 打包键区分轴拆分 | `irvc-cpu/src/conv/deconv2d_weight.rs` 单测 `axis_split_distinguishes_packed_weights` |
| index 并行检索与串行一致 | `irvc-pipeline/src/index/search.rs` 单测（合成小索引，`par_chunks` 路径与逐行结果逐位一致） |
| FFT/cents 常量复用不改结果 | 既有 `stage_parity` golden（ignored） |
| 行为不变 | 既有全量测试 + 三个全链 golden |

### 不改动的实现

- `irvc-onnx` 解析器、后端 trait 方法签名、golden 夹具、质量阈值。
- `Graph::run` 语义（每次重置 RNG、设备权重缓存按 owner 清理）。
- `deconv` 的乘积与 scatter 算法（只换权重来源）。

## 完整离线管线（DC 阻断 + TOML 配置 + 缺失参数，2026-12-19）

### 流程

1. **DC 阻断**：`audio::highpass_16k(x: &[f32]) -> Vec<f32>` 复刻 scipy `sosfiltfilt(butter(5, 48, 'high', fs=16000, output='sos'), x)`：硬编码 3 段 SOS 与 `sosfilt_zi`（f64 常量，取自 scipy 1.16.3），ntaps=6、padlen=edge=18 的 odd 延拓（左 `2x[0]-x[18..1]`，右 `2x[-1]-x[-2..-20]`），前向 sosfilt（DF2T）→ 反向 sosfilt（zi 乘 `y[-1]`）→ 反向 → 去 `edge`；全程 f64，输出转 f32。接入点：`run_features` 里 16k 重采样之后、`reflect_pad` 之前；`run_f0` 里把 padded 主采重采样到 16k 之后、`log_mel` 之前。`params.highpass` 控制（默认 true）。
2. **golden 重导**：`scripts/export_wav_golden.py`、`export_stage_golden.py` 改读 `fixtures/golden/irvc-v2.toml`（`tomllib`）；16k 管线加 `signal.sosfiltfilt(sos, wav16k)`（contentvec 在 pad 前）；f0 先在脚本里 `librosa.resample(wav_padded_main, 40000, 16000)`、高通后传 `orig_sr=16000` 给 predictor。重导覆盖 `fixtures/golden/` 里的阶段数组与 `linxi_onnx_test.wav`、`out_pre_rms.npy`；旧夹具先拷为 `*_nohp.npy` / `linxi_onnx_test_nohp.wav` 保留，用于 `highpass=false` 等价测试。
3. **配置**：`config/mod.rs` 的 `Params::from_file` 只读 TOML（`config/json.rs` 删除）；`irvc-v2.toml` 默认在仓库根（`env IRVC_V2_CONFIG` 可改），平坦 `key = value`，支持 `#` 注释与字符串/整数/浮点/布尔；未知键报 `Error::Params`，类型/范围错报 `Error::Params`。CLI `convert` 与 `bench` 的 `--params` 换为 `--config`（默认 `irvc-v2.toml`）；fixtures 目录解析：`IRVC_V2_FIXTURES` > 配置文件父目录含 `mel_basis_htk.npy` 时用父目录 > `fixtures/golden`。
4. **新参数接线**（均在 `Params`，除 highpass 外默认关闭）：
   - `f0_autotune` / `f0_autotune_strength`：`run_f0` 中 median 滤波后、量化前，逐帧把 pitchf 按 Applio `note_dict`（C2..C6，A4=440）吸附并按 strength 线性混合；autotune 开启时按 Applio 分支不乘 `pitch` 半音。
   - `proposed_pitch` / `proposed_pitch_threshold`：valid f0 插值中位数 → `up_key = clamp(round(12*log2(threshold/median)), ±12)` → 乘 `2^((pitch+up_key)/12)`；开启时用此乘法替代普通 `2^(pitch/12)`。
   - `clean_audio` / `clean_strength`：`denoise::spectral_gate(x, sr, strength)`：STFT 1024/hop 256/hann、逐 bin 噪声底（帧幅度中位数）门限，衰减量 = strength。
   - `post_process` + `post_*`：`post_fx` 模块按 Applio 顺序施加 reverb → limiter → gain → compressor → delay，末尾追加可选低通 `post_lowpass`/`post_lowpass_hz`（二阶 Butterworth 双二阶节，`Q = 1/√2`，12 dB/oct，系数按 `sample_rate` 与截止频率现算，Direct Form II 转置；各效果独立开关 `post_reverb` 等）。
   - `resample_sr`：>0 且 ≥16000 时，在 `change_rms` 之后、`peak_normalize` 之前重采样输出并改变输出采样率；否则沿用 `sample_rate`。
   - `export_format`：WAV（现有 f32 WAV）/ FLAC（flacenc）/ MP3（sori-mp3-enc）；输出样本转 i16 交给编码器。
   - `sid`：写入 generator 的 `ds` 输入（单人模型接受无影响）。

### 模块与内部数据

| 路径 | 内容 |
|---|---|
| `irvc-pipeline/src/audio.rs` | `highpass_16k` + 硬编码 SOS/zi/odd 延拓常量 |
| `irvc-pipeline/src/config/mod.rs` | `Params` 全字段（含 `PostFx` 子参数结构）、TOML 解析、校验；`config/json.rs` 删除；`config/toml.rs` 的 `parse_flat`（配置，严格：拒 `[table]`/重复键/非有限浮点）与 `parse_top_level`（`model.toml`） |
| `irvc-pipeline/src/denoise.rs`（新） | `spectral_gate(&[f32], sr, strength) -> Vec<f32>`，使用 `mel::Fft` 的逆变换 |
| `irvc-pipeline/src/post_fx.rs`（新） | `apply(&mut [f32], sr, &PostFx)`；`reverb`/`limiter`/`compressor`/`gain`/`delay`/`lowpass` 六个函数；`post_lp.rs` 放低通双二阶节（`Lowpass` 参数与 `LpState` 流式状态，离线与实时共用） |
| `irvc-pipeline/src/export.rs`（新） | `encode(format, sr, samples) -> Result<Vec<u8>>`（WAV/FLAC/MP3） |
| `irvc-pipeline/src/f0.rs` | `autotune_f0`（`crate::autotune` 的 54 音表）、`proposed_pitch_up_key` |
| `irvc-pipeline/src/pipeline/{convert,stages}.rs` | 高通接入、autotune/proposed、denoise、post_fx、resample_sr、sid |
| `irvc-cli/src/convert.rs` | `--config`；用 `export::encode` 写输出；`bench/args.rs` `--config` |
| `scripts/export_{wav,stage}_golden.py` | 读 TOML、加高通、重导夹具 |

TOML 新键默认值：`highpass=true`、`f0_autotune=false`、`f0_autotune_strength=1.0`、`proposed_pitch=false`、`proposed_pitch_threshold=155.0`、`clean_audio=false`、`clean_strength=0.5`、`post_process=false`、`post_reverb=false`（room_size 0.5/damping 0.5/wet_level 0.33/dry_level 0.4/width 1.0）、`post_limiter=false`（threshold_db -6.0/release_ms 0.05）、`post_gain=false`（gain_db 0.0）、`post_compressor=false`（threshold_db 0.0/ratio 1.0/attack_ms 1.0/release_ms 100.0）、`post_delay=false`（delay_seconds 0.5/feedback 0.0/mix 0.5）、`post_lowpass=false`（cutoff_hz 8000.0，>0 且 < `sample_rate/2`）、`resample_sr=0`、`export_format="WAV"`、`sid=0`。

### 批次

1. 红测试（不依赖模型）：highpass 与夹具 parity、TOML 解析/非法值/未知键、autotune/proposed_pitch 数值、spectral_gate、post_fx 各效果（含低通通带/阻带）、resample_sr、export 编码、sid。
2. 实现 DC 阻断 + 重导夹具与脚本 + 适配 golden 阈值。
3. 实现 TOML 配置 + CLI/bench `--config` + 删除 JSON 读取。
4. 实现新参数并接入 convert 链。

### 条款与红测试落点

| 规格条款 | 测试 |
|---|---|
| DC 阻断与夹具一致 | `irvc-pipeline/tests/highpass_parity.rs`（max_abs_diff < 1e-6） |
| highpass=false 与旧夹具等价 | `offline_chain.rs`（既有 cpu golden `nohp` 夹具，B1） |
| highpass 默认开后 golden | `offline_chain.rs` / `vulkan_parity.rs` 重导后 B1 |
| TOML 解析与非法值/未知键报错 | `irvc-pipeline/tests/config_toml.rs` |
| autotune/proposed_pitch | `irvc-pipeline/tests/f0_adjust.rs` |
| clean_audio、post_process、export_format（容器/编码）、resample_sr/sid（解析与拒绝） | `irvc-pipeline/tests/extra_params.rs` 与 `export.rs`/`denoise.rs`/`post_fx.rs` 内联单测 |
| resample_sr / sid / clean_audio / post_process 的 convert 端到端 | `irvc-pipeline/tests/offline_chain.rs::offline_extra_params_end_to_end`（ignored，需模型） |
| 16 s 真实音频全参数用时 | `convert --config` 含全参数（报告数值） |

### 不改动的实现

- 已有 8 个参数的默认值与语义；`model.toml` 格式；golden 阈值 B1；`bench` 输出格式。

## 实时流式推理引擎（里程碑 2，2026-12-19）

### 流程

1. **帧协议**（`realtime/frame.rs`）：头 22 字节小端：`IRVC`（4）+ 版本 u16=1 + 流 id u32 + 序号 u32 + 采样率 u32 + nsamples u16 + 保留 u16=0；后接 `nsamples` 个 PCM16LE 单声道样本（`i16/32768`）。`write_frame/read_frame` 走 `Read/Write`；magic/版本/截断/上限（nsamples ≤ 65535）错显式报错。
2. **环形缓冲**（`realtime/ring.rs`）：输入样本入 `SampleRing`：`Vec<f32>` 线性缓冲 + 每样本绝对序号 + 每块入站时间戳（`arrival: VecDeque<(u64 end_idx, Instant)>`）。`backlog_ms = (buffered − (window + front_pad)) / sr * 1000`。
3. **滑动窗调度**（`realtime/engine.rs`）：`StreamEngine::push_block(samples, arrival)` 追加输入；当 `buffered ≥ window + front_pad` 时循环处理：取分析 span（`front_pad` 历史 + `window` + `front_pad` lookahead；历史由引擎在每次丢弃 hop 样本时保留，流开局不足部分补零），跑一次完整前/后端（`window_hop`）；得到窗口输出 `y[0..W]`；**重叠保存**：取 `chunk = y[C..C+H]`，`C = W − H − R`（`R = rt_right_ctx_ms`）；**交叉淡化**：保留上一窗的尾段 `prev_tail = y_prev[C+H..C+H+F]`（`F = min(C, H, R)`），当前块头 `F` 个样本与 `prev_tail` 线性混合（权重 `i/F` → `1`）；输出 `chunk`；丢弃已耗 `H` 个样本。处理失败返回错误。
4. **延迟**：输出块起点样本序号 `a = next_win_start + C`，查 `arrival` 中覆盖 `a` 的块时间戳 `t_a`；`latency_ms = now − t_a`。汇入 `Stats`（`realtime/stats.rs`，排序取 P95）；门禁为 `latency_budget_ms() = 0.9 × window_ms`。
5. **堆积门禁**：每次处理前算 `backlog_ms`，若 `> rt_backlog_limit_ms` 直接 `panic!("realtime backlog ...")`。`Stats` 记录 `hops`、`latencies_ms`、`max_backlog_ms`、`hop_wall_ms`。
6. **会话状态**（`realtime/state.rs`）：`Session { rng: NumpyRng, fx: StreamFx, gain: GainEma, hop: HopCtrl, hop_index, front: FrontRows, front_builds }`。`window_hop` 用会话 `rng.randn_f32(192*t_len)` 连续抽样（不再每个 hop 新建 RNG）；`serve` 预热使用独立临时 `Session`，不推进正式会话 RNG/前端状态。
7. **流式后处理**（`realtime/stream_fx.rs`）：每子效果独立状态：`ReverbState`（8 comb/4 allpass 缓冲区+写指针+store）、`DelayState`（延迟线+写指针+反馈）、`LimiterState`/`CompressorState`（包络 `env`）、`LpState`（双二阶节两个状态量）、`gain` 无状态；`StreamFx::process(chunk, sr)` 按 `reverb→limiter→gain→compressor→delay→lowpass` 顺序；分块处理等价整段 `post_fx::apply`。
8. **VAD**（`realtime/vad.rs`）：按输入 50 ms 块算能量（RMS）与零交叉率；噪声底 = 最近 10 s 非静音块（RMS > 1e-5）的最小 RMS（不含当前块），门限为噪声底的倍数：`ratio ≥ high` → 块语音；`ratio ≤ low` → 块静音；中间保持（块级滞回）；零交叉率 > 0.5 恒判非语音。门控状态：连续 2 个语音块开门、连续 4 个非语音块关门；引擎按输入块记录判决（`realtime/gate.rs` 的 `GateHist`，带绝对样本区间），每跳的语音判定取该跳覆盖区间内是否有语音块（不受更晚 lookahead 块影响）；非语音跳跳过推理、直接输出零块（仍推窗/推进）。`rt_vad=true` 默认开。
9. **动态步长**（`rt_min_hop_ms`/`rt_max_hop_ms` 均 >0 时启用）：`HopCtrl` 维护 EMA 的每跳墙钟 `t_hop`；每 `hop` 后：`t_hop > 0.8*H` → `H` 向 `max` 步进；`t_hop < 0.4*H` 且 `H > min` → `H` 向 `min` 步进；否则保持。默认固定 `rt_hop_ms`。
10. **TCP 服务**（`realtime/net.rs`）：`serve(listener, engine, opts, timing) -> Result<Stats>`；读帧校验 seq 连续、流 id 一致、采样率=模型采样率（不等显式报错）；调 `engine.push_block`；把输出按 `rt_block_ms` 块长发帧（回推 seq 从 0 递增，流 id 回显）；`--duration-ms` 计时/对端关闭/零长帧结束；结束后发完剩余块。
11. **mock 对端**（`realtime/mock.rs`）：`run_client(addr, duration, sr, block_ms, ...)` 生成合成语音（扫频正弦/调制），按实时速度推送、并发读回，记录往返；用于测试与压测。
12. **引擎窗口函数**：`OfflinePipeline::window_hop(span, backends, session) -> Result<Vec<f32>>`：`rt_front_pad_ms = 0` 时 span 即窗口（含可选增量复用 `window_front`）；`> 0` 时 `padded_front` 在 span 上跑 `run_features/run_f0`（`pad_seconds=0`），按 `pad_rows = rt_front_pad_ms / 10` 切出 `rt_window_ms / 10` 行窗口帧；然后 `align_lengths` → `apply_index` → `protect_rows` → 会话 RNG 抽 noise → `run_generator` → `window_post`（`change_rms` 对照窗口输入、可选 `clean_audio`、`GainEma`）→ 返回窗口输出（长度对齐 `W`）。增量前端代码在 `pipeline/front_reuse.rs`（与前端附加互斥）。

### 模块与内部数据

| 路径 | 内容 |
|---|---|
| `irvc-pipeline/src/realtime/{mod,frame,ring,engine,stats,vad,state,stream_fx,net,mock}.rs` | 新模块（每文件 ≤250 行） |
| `irvc-pipeline/src/pipeline/{window,front_reuse}.rs` | `window_hop`/`padded_front` 与可选增量前端 |
| `irvc-pipeline/src/config/{mod,keys,validate}.rs` | `rt_*` 字段、默认值、TOML 键、校验（`hop+right_ctx < window`、`min≤max`、block>0、window≥10ms、`rt_front_pad_ms` 为 0 或 ≥20 的 10 ms 倍数、与 `rt_front_ctx_ms` 互斥） |
| `irvc-pipeline/src/pipeline/stages.rs` | `draw_rnd_with(&mut NumpyRng, t_len)`；`window_hop` 复用 `run_features/run_f0/run_generator`（`pub(crate)`） |
| `irvc-cli/src/serve.rs`（新） | `serve` 子命令：参数解析、加载管线与后端、预热、监听、统计打印 |
| `irvc-cli/src/main.rs` | 注册 `serve` 子命令、USAGE |

### 批次

1. 状态原语（`stream_fx`、`vad`、`numpy_rng` 连续抽样）+ 单测。
2. 帧协议+环形缓冲+引擎调度（可注入窗口函数供离线单测）+ 重叠/交叉淡化/延迟/堆积测试。
3. `window_hop` 真实推理 + `serve` CLI + mock 对端 + TCP 端到端测试。
4. 短档压测（回归）+ 1h `--ignored` 长档 + 三组配置 300/100、400/200、500/250 实测。

### 条款与红测试落点

| 规格条款 | 测试 |
|---|---|
| 帧编解码/错误 | `irvc-pipeline/tests/realtime_frame.rs` |
| 重叠保存/交叉淡化/延迟与堆积计算 | `irvc-pipeline/tests/realtime_engine.rs`（注入窗口函数：右上下文定位、前端附加 span/历史、90% 窗长预算） |
| VAD 滞回状态机 | `irvc-pipeline/tests/realtime_vad.rs` |
| 流式 post_fx 分块==整段 | `irvc-pipeline/tests/realtime_fx.rs` |
| RNG 连续（不重置前缀） | `irvc-pipeline/tests/realtime_rng.rs` |
| TCP 端到端 + 压测（短档/1h） | `irvc-pipeline/tests/realtime_stream.rs`（ignored，需模型+GPU） |
| 三组配置实测 | `serve` + mock 运行，报告数值 |

### 不改动的实现

- 离线 `convert` 路径、`bench` 输出格式、`post_fx::apply` 整段实现（仅新增流式版本）、golden 阈值。

## 默认参数与四个质量方向（2026-12-19，formant smoothing / F0 修复 / refinement passes）

### 流程

1. **默认参数**：`Params::default()` 与仓根 `irvc-v2.toml` 同步改为 `pitch=9`、`index_rate=0.85`、`protect=0.15`（其余默认不变）。新键 `f0_repair=false`、`formant_smooth=0.0`、`refine_passes=0`。
2. **`formant_smooth`**（`crates/irvc-pipeline/src/formant.rs`）：`smooth_rows(feats, t_len, 768, strength)` 对特征行做时间轴 EMA：`y[0]=x[0]`，`y[t]=(1-s)·x[t]+s·y[t-1]`；s=0 时直接返回（逐位不变）。调用点：`convert.rs`（索引混合后、protect 前）、`window.rs` 的 `window_hop`、`hop.rs` 的 `front_hop`（同位置）。实时在窗口行内平滑（不跨窗携带 EMA 状态）。
3. **`f0_repair`**（`crates/irvc-pipeline/src/f0_repair.rs`）：`repair(&[f32]) -> Vec<f32>`；对每个 voiced 帧（>0）取 ±2 帧窗口内含自身的全部 voiced 帧（至少 3 个）的中位数 m，若 `f>1.5·m` 或 `f·1.5<m` 则替换为 m；未定音帧与不足 3 个 voiced 帧的窗口保持原值。调用点：`stages.rs::run_f0` 中值滤波（`filter_radius`）之后、半音偏移/autotune 之前（离线/实时共用该函数）。
4. **`refine_passes`**（`convert.rs`）：`convert` 拆为 `convert_core`（重采样→front→align→index→formant→protect→generator→trim，返回裁剪后音频与该 pass 的 stage ms）+ 末尾 `finish_audio`（`rms_mix_rate`→可选 `clean_audio`→`post_process`→`resample_sr`→`peak_normalize`）。`convert` 先跑 `convert_core`，随后对 `0..refine_passes` 用克隆管线（`pitch=0`、`proposed_pitch=false`、`refine_passes=0`，其余参数相同）把上次裁剪输出再喂入 `convert_core`；stage 耗时按阶段名累加，`total_ms` 覆盖全部 pass。实时路径（`window_hop`、`HopPipeline::run`）在 `refine_passes>0` 时返回 `Error::Params`。
5. **配置**：`config/keys.rs` 新增 `f0_repair`/`formant_smooth`/`refine_passes` 解析；`config/validate.rs` 的 FX 校验拆到 `config/validate_fx.rs`（腾出 250 行额度）；`validate_extra` 增 `formant_smooth ∈ [0,1]`、`refine_passes <= 5`。
6. **golden 夹具重导**：`scripts/export_stage_golden.py`、`export_wav_golden.py` 读取 `irvc-v2.toml`；新默认下重导 `fixtures/golden/*`（`linxi_onnx_test.wav`、`out_pre_rms.npy`、`feats*.npy`、`pitch*.npy`）与 `linxi_onnx_test_nohp.wav`（highpass=false 同默认）。`stage_parity.rs`/`vulkan_parity.rs` 不再硬编码 protect/pitch/filter_radius，改为从配置读取。
7. **实时音质门禁**：`realtime_quality.rs` 的 `params()` 在校准档（`pitch=0`、`index_rate=0.75`、`protect=0.33`、`filter_radius=3`、`highpass=true`）上测，阈值保持 `env_r≥0.90 / f0_r≥0.65 / med≤0.02 / voiced≥100`；窗参数仍取配置。默认档（9/0.85/0.15）实测另记入 spec/outline。

### 模块与内部数据

| 路径 | 内容 |
|---|---|
| `irvc-pipeline/src/formant.rs`（新） | `smooth_rows(&mut [f32], t_len, dim, strength)`；空/strength≤0 不变 |
| `irvc-pipeline/src/f0_repair.rs`（新） | `repair(&[f32]) -> Vec<f32>`（±2 voiced 邻帧中位数跳变修复） |
| `irvc-pipeline/src/pipeline/{convert,refine}.rs` | `convert` 循环 `refine_passes`、`convert_core`/`finish_audio` 拆分；`refine.rs` 的 `StageMs`、`refine_pipeline`（pitch=0/proposed_pitch=false）、`reject_realtime_refine` |
| `irvc-pipeline/src/pipeline/{stages,window,hop}.rs` | `run_f0` 接 `f0_repair`；三处接 `formant_smooth`；`window_hop`/`HopPipeline::run` 拒绝 `refine_passes>0` |
| `irvc-pipeline/src/config/{mod,keys,validate,validate_fx}.rs` | 新字段/默认值/键/校验；FX 校验拆分 |
| `irvc-v2.toml` | `pitch=9`、`index_rate=0.85`、`protect=0.15`、`f0_repair=false`、`formant_smooth=0.0`、`refine_passes=0` |
| `tests/config_toml.rs` | 默认值断言更新 + 新键解析/越界测试 |
| `tests/quality_params.rs`（新） | `smooth_rows`、`repair`、`refine_passes` 配置校验与非模型端到端（ignored） |
| `tests/stage_parity.rs` `tests/vulkan_parity.rs` | 从配置读 protect/pitch/filter_radius |
| `tests/realtime_quality.rs` | 门禁校准参数档 |

### 批次

1. 红测试：`config_toml.rs` 默认值/新键校验、`quality_params.rs`（`smooth_rows` EMA、`f0_repair` 合成跳变、`refine_passes` 校验与实时拒绝）。
2. 实现：config 字段/键/校验拆分、`formant.rs`、`f0_repair.rs`、`convert.rs` 循环与 `derived_refine`、`stages/window/hop` 接线。
3. 重导 golden 夹具 + 更新 `stage_parity`/`vulkan_parity`/`realtime_quality`。
4. 门禁：fmt/clippy/全量测试/scale_limits/ignored golden/离线三后端 B1；试听文件与数值记录。

### 条款与红测试落点

| 规格条款 | 测试 |
|---|---|
| 默认 `pitch=9/index_rate=0.85/protect=0.15/f0_repair=false/formant_smooth=0/refine_passes=0` | `config_toml.rs::defaults_match_spec` |
| `formant_smooth` EMA 与 s=0 不变 | `quality_params.rs::formant_smooth_ema_matches_formula` |
| `f0_repair` 修跳变、保留颤音/未定音 | `quality_params.rs::f0_repair_fixes_octave_spike` 等 |
| `refine_passes` 0..=5 校验、实时拒绝 | `config_toml.rs::out_of_range_values_are_params_errors`；`quality_params.rs::refine_rejected_in_realtime` |
| 离线 refinement 端到端（ignored） | `quality_params.rs::offline_refine_passes_change_output` |
| golden B1 重导后通过 | `offline_chain.rs` / `vulkan_parity.rs`（ignored） |
| 实时音质校准档阈值 | `realtime_quality.rs`（ignored） |

### 不改动的实现

- 离线管线前后端数值语义（新参数默认关，除默认 pitch/index_rate/protect 外无行为变化）；`f0_method` 仍只支持 rmvpe（不接 Crepe 模型）；实时引擎核心调度不变；golden 阈值 B1 不变。

### 实时客户端与虚拟声卡（2026-12-19）

#### 流程

1. **参数（TOML）**：客户端不再有逐项命令行标志，全部参数从与 `serve` 共用的 `irvc-v2.toml` 读取（平坦 `key = value`，`--config <toml>` 或 `IRVC_V2_CONFIG` 指定，默认仓根 `irvc-v2.toml`）：`client_server`（`"127.0.0.1:17600"`）、`client_capture`（`"@DEFAULT_SOURCE@"`，空串=默认源）、`client_playback`（`"@DEFAULT_SINK@"`，空串=默认 sink）、`client_dev_rate`（48000，>0）、`client_dev_block_ms`（20，>0）、`client_input_wav`（`""`，非空=WAV 文件模式）、`client_output_wav`（`""`，非空=写 WAV 不播放）、`client_duration_ms`（0=不限）、`client_stream_id`（1）。模型采样率与发送块长取同一文件的 `sample_rate` 与 `rt_block_ms`（与 `serve` 一致）。空串映射为 `None`（Pulse 默认源/sink、无 WAV），`client_duration_ms = 0` 映射为 `None`。
2. **采集**：Pulse 后端 `pa_simple_new`（PLAYBACK=0 即 RECORD 方向，s16le，1ch，`dev_rate`）→ `pa_simple_read` 读 `dev_block` 个样本 → f32；累加进缓冲，凑满 `block_ms`（模型采样率下 `block = sr * block_ms/1000`）块并通过 `resample(dev_rate → sample_rate)` 转成模型采样率样本（先按块重采样整个缓存）。
   - WAV 文件后端：`read_wav` 读入（任意采样率），按 `dev_rate` 重采样到 `dev_rate` 后用同一路径送入 link（用于无设备验证）。
3. **发送节拍**：`Link::send_block` 对第 k 块用墙钟 `start + k*block_ms` 睡眠对齐后 `frame::write_frame(stream_id, seq, sample_rate, block)`；`write_frame` 走 `TCP_NODELAY` 的 `TcpStream`；EOF 时发零长终止帧。
4. **接收**：独立线程 `frame::read_frame` 循环，收到一帧（模型采样率）→ `resample(sample_rate → dev_rate)` → 写入播放环形缓冲（VecDeque，上限 8 块）；错误回传主线程。
5. **播放**：Pulse 后端 `pa_simple_write` 从环形缓冲取 `dev_block` 个样本写设备（缓冲空时补零，保持采样率时钟）；`client_output_wav` 非空则把 f32 串起来写 WAV（用于验证）。
6. **统计**：`ClientStats { frames_sent, frames_recv, out_samples, max_send_lag_ms }`；结束打印 `ok: ...`。
7. **虚拟声卡**：文档（`docs/client.md`）给出 Linux：`pactl load-module module-null-sink sink_name=irvc_vout sink_properties=device.description=irvc_vout`，配置 `client_playback = "irvc_vout"`，应用选 `irvc_vout.monitor` 作麦克风；Windows 计划 VB-CABLE（本轮不做）。

#### 模块与内部数据

| 路径 | 内容 |
|---|---|
| `crates/irvc-client/src/main.rs` | CLI 入口（仅 `--config <toml>` 与 `--help`）、错误退出码 |
| `crates/irvc-client/src/cli.rs` | `ClientOpts`（含 `from_params`）与 `parse_args`（只解析 `--config`，读 `Params::from_file` 后映射） |
| `crates/irvc-pipeline/src/config/{mod,keys,validate}.rs` | `Params` 新字段 `client_*`（默认值、TOML 键、`client_dev_rate > 0` / `client_dev_block_ms > 0` 校验） |
| `crates/irvc-client/src/link.rs` | `Link`（TcpStream、`TCP_NODELAY`、`send_block` 节拍、接收线程 `recv_loop`） |
| `crates/irvc-client/src/audio.rs` | `PulseIn`/`PulseOut`（`libpulse-simple` extern FFI），`wav_in`/`wav_out` |
| `crates/irvc-client/src/run.rs` | 主循环（采集/重采样/发送/接收/播放/统计） |
| `crates/irvc-client/Cargo.toml` | 依赖 `irvc-core`、`irvc-pipeline`（use `realtime::frame`、`resample`、`wav`） |
| `docs/client.md` | 使用说明、虚拟声卡步骤、Windows 移植注记 |

#### 批次

1. 红测试：`frame` 往返、`Link::send_block` 节拍（注入假对端）、`PulseIn/Out` 参数结构、客户端重采样路径（合成正弦 48k→40k→48k 幅度保持）。
2. 实现 `irvc-client` crate + `irvc-v2-client` bin + WAV 模式；PulseAudio FFI。
3. 本机验证：`serve --once` + 客户端 WAV 模式端到端；PulseAudio null-sink 环回实测（采集 null-sink monitor → serve → 播放/存 WAV）并记录延迟。
4. 文档与提交。

#### 条款与红测试落点

| 规格条款 | 测试 |
|---|---|
| CLI `--config` 读 TOML、`client_*` 映射与默认值 | `irvc-client/tests/client_cli.rs`；`irvc-pipeline/tests/config_toml.rs` |
| 帧往返 + 节拍（不依赖设备） | `irvc-client/tests/client_link.rs` |
| 客户端重采样 48k↔40k 保持幅度/样本数 | `irvc-client/tests/resample_path.rs` |
| WAV 文件模式端到端（需模型，ignored） | `irvc-client/tests/wav_e2e.rs` |
| 服务端断开显式报错 | `client_link.rs::server_close_is_error` |

#### 不改动的实现

- `serve` 协议与服务端循环；`realtime::frame` 格式；模型默认配置。

## 不改动的实现

无（全新工作区，不迁移旧代码）。

