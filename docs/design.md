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
- `Params`（离线参数）：`pitch, index_rate, protect, rms_mix_rate, filter_radius, rnd_seed`，默认来自 fixtures/golden/params.json，可被 CLI 覆盖。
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
| `irvc-cli/src/bench.rs` `bench/args.rs` | `--params`、`stage_budget`/`pipeline_budget`、`pipeline` 行 |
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

## 不改动的实现

无（全新工作区，不迁移旧代码）。
