# 规格：Iridium-RVC-v2 离线变声管线与计算后端抽象

> 状态：已确认（2026-12-18）；2026-12-19 新增「完整离线推理管线」与「进程内产物缓存与派生表复用」两节。

## 行为

### 离线变声（里程碑 1）
- 输入：单声道 WAV（任意采样率）；输出：单声道 WAV，采样率 = 模型 `sample_rate`（linxi 为 40000 Hz），输出样本数与输入在目标采样率下的样本数一致。
- 管线按以下顺序执行，与参考实现（`scripts/export_wav_golden.py` 记录的 `tts-with-rvc-onnx` 链路）行为一致：
  1. 输入重采样到目标采样率；
  2. 反射填充（3 s）；
  2a. DC 阻断：对送 ContentVec 与 RMVPE 的 16 kHz 音频做 5 阶 48 Hz Butterworth 高通（`sosfiltfilt` 语义，默认开，`highpass=false` 可关）；
  3. ContentVec（16 kHz）：重采样到 16 kHz → 16 kHz 反射填充 → 编码器 → 时间轴 ×2 上采样得到 `feats[T, 768]`；
  4. RMVPE：40 kHz 反射填充窗口 → STFT log-mel（`mel_basis_htk`）→ 模型 → salience 解码 → 中值滤波（`filter_radius`）得到 `pitchf`；`f0_repair=true` 时对 voiced 帧做跳变修复（±2 帧窗口内含自身至少 3 个 voiced 帧时，与窗口中位数比值 >1.5 或 <1/1.5 则替换为该中位数，未定音帧不动）；按 `pitch` 半音偏移并量化得到 `pitch`（1..255）；
  5. 索引混合：`index_rate > 0` 且模型带索引时，用 Faiss 索引检索最近邻并按 `1/(d²+1e-8)` 加权，按 `feats = (1-rate)·feats + rate·blended` 混合 `feats`；
  6. pitch 对齐到 `feats` 帧数（长度不足用末值/线性插值补齐，过长截断）；
  6a. `formant_smooth`（[0,1]）：对 `feats` 的行做时间轴 EMA `y[t] = (1-s)·x[t] + s·y[t-1]`（`y[0]=x[0]`；s=0 时不改动）；
  7. `protect`：未定音行（`pitchf <= 0`）按 `feats = protect·feats + (1−protect)·feats_raw` 与索引混合前的 ContentVec 行混合（`feats_raw` 即第 3 步输出的行，与 `feats` 同形状）；定音行不变；`protect >= 0.5` 不处理；
  8. 生成器：输入 `phone[1,T,768]`、`phone_lengths[1]`、`pitch[1,T]`、`pitchf[1,T]`、`ds[1]`、`rnd[1,192,T]`，输出 `audio[1,1,T*400]`；
  9. 去掉 3 s 填充、按输入长度裁剪；
  9a. `refine_passes`（0..=5）：离线 `convert` 在首次转换完成后，将裁剪后的输出作为输入再走一遍前端+索引+protect+formant 平滑+生成器（后续 pass 使用 `pitch=0`、`proposed_pitch=false`、`refine_passes=0`），最多 `refine_passes` 次；各 pass 的 stage 耗时累加进 metrics；实时路径（`window_hop`、`HopPipeline::run`）配置 >0 时显式报 `Error::Params`；
  10. RMS 混合（`rms_mix_rate`）与峰值归一化（`/ (max/0.99)` 若 `>1`）。
- `rnd` 噪声由种子生成（`rnd_seed`）；给定夹具 `rnd.npy` 内容一致时结果与参考一致。
- 参数来源：TOML 配置文件（`--config <toml>`，默认 `irvc-v2.toml`）或 CLI 参数覆盖；**不再读 JSON**。模型元数据来自 `output_model/onnx/linxi/model.toml`。

### 计算后端抽象
- 定义统一的后端接口，提供至少两个实现：
  - `cpu`：x86-64 AVX-512（运行时探测，支持 AVX2 回退）；
  - `vulkan`：原生 Vulkan compute（SPIR-V）。
- 每个管线阶段在执行时绑定一个后端；一条管线内不同阶段可使用不同后端（例如生成器用 `vulkan`，其余用 `cpu`）。
- 后端选择：
  - `--backend cpu`：全部阶段 CPU；
  - `--backend vulkan`：全部阶段 Vulkan（不支持的后端必须在启动时报错，不静默切换）；
  - `--backend hybrid`：生成器 Vulkan，其余 CPU；
  - `--backend auto`：有 Vulkan 设备时等价 `hybrid`，否则 `cpu`（日志说明选择）。
- 缺少模型文件、权重名不匹配、维度不符、Vulkan 设备/驱动不可用：返回明确错误并退出非零状态；不静默回退。

### 性能工程（2026-12-18 提案，四线全做）

- **跨 hop 流水线**：流式 hop 管线（`HopPipeline::run`）对一串 hop 窗口重叠调度——hop k 的 generator 与 hop k+1 的 front（ContentVec + RMVPE + index + protect）并行执行；输出与逐 hop 串行执行结果 bitwise 相同（cpu 后端）。hop 窗口直接作为前端输入（不施加离线 3 s 反射填充）；离线 `convert` 保持单窗整段语义不变。任一阶段失败时整次 `run` 返回该错误，不吞掉、不产出部分结果。
- **CPU 前端内核并行切分**：matmul/gemm 在行任务数不足以填满线程时按列带并行切分（每个列块一次流式读取、跨行块复用）；2D Conv 复用共享稠密乘积，整幅面板装得下（上限 16 MiB）时乘积直接写输出 `y`，否则按输出位置分块；2D ConvTranspose 按输出相位分解走稠密乘积；与旧实现的值差在 parity 容差内（浮点舍入）；同后端两次运行 bitwise 相同仍成立。1D conv 未改。
- **Vulkan 批次与宿主边界**：设备批容量从 64 个描述符集提到 1024（描述符池同扩）；每批最多录制 64 次派发即提交（`BATCH_DISPATCHES`），保证单次队列提交的运行时间远低于驱动看门狗（实测单批超过 ~2 s 触发 radv context lost）；GRU 递推按 GPU 工作量预算切块（每步权重元素 `3*hidden*(input+hidden)`，预算 `GRU_DISPATCH_WORK`=64M；RMVPE seq=2272 时 136 步/块、17 块，单块约 72 ms），每个块单独提交并等待（含 GRU 的批次只有该块），因此不受 64 次派发上限约束；普通算子的单派发 GPU 时间由网格决定（长输入实测最重 190 ms，64 次派发整批 ≤0.94 s）；`--backend vulkan` 下 ContentVec 与 RMVPE 两个前端阶段顺序执行（不并发占用同一设备的两个队列），其余后端组合的前端并行不变；批内每个派发只在它与尚未加栅栏的先前派发共享缓冲区（读被写、写被读、写被写）时插入一次 shader-write 屏障，结果与逐派发全屏障一致；`Split` 在设备执行（逐输出切片，尺寸取 sizes 输入 / `split` 属性 / 均分，与宿主结果逐位相同）；`BatchNormalization`、`Equal`/`Less`/`Greater`、`Where`、`CumSum` 在 F32、rank ≤ 6、元素数 > 0 时在设备执行（`Where` 的 cond 须为设备张量，设备掩码为 F32 0/1；`CumSum` 轴向规则与宿主共用 `norm_axis`），`ReduceMean`/`ReduceSum` 要求设备输入，`RandomNormalLike` 只读输入形状不下载；其余宿主算子（`ConstantOfShape`、`ScatterND`、`Range`、`Cast`（非 F32）、`Expand` 等）保持宿主执行；设备路径输出与宿主路径在 B1 阈值内一致。单次运行（warm）跨越 CPU/GPU 边界的搬运计数：contentvec uploads 2 / downloads 2，rmvpe 1 / 1，generator 9 / 1。
- **同图 CPU/GPU 并行（未启用）**：同一张图内把大算子在 CPU 与 GPU 之间按输出块切分的原型实测为负收益（generator T=34：纯 GPU 65 ms → 切分后 89 ms；T=170：181 → 296 ms；T=340：335 → 561 ms；数值一致 mad=0.000000）。逐节点切分需要的设备-主机往返与批次同步开销超过并行收益，因此该路径不进入链路，不做；重新评估需要先有免同步的共享内存或算子级融合路径。

### 完整离线推理管线（2026-12-19 提案，已拍板）

- **DC 阻断**：16 kHz 域对送 ContentVec 与 RMVPE 的音频施加 5 阶 48 Hz Butterworth 高通（Applio `signal.filtfilt(butter(5, 48, 'high', fs=16000))` 的 `sosfiltfilt` 语义），默认开；`highpass = false` 关闭。与 `fixtures/golden/highpass_filtfilt_16k.npy` 的 parity 测试确定实现一致。输入不足 `3*(2*3+1-1)=18` 个样本时显式报错（同 scipy 的 padlen 拒绝）。
- **golden 重新导出**：参考链（`scripts/export_wav_golden.py`、`export_stage_golden.py`）同步加入高通后重新导出 golden 夹具；质量门禁按新夹具重新测量与登记。`highpass=false` 时的输出与旧夹具仍应等价。
- **配置完全改为 TOML**：`--config <toml>`（默认仓根 `irvc-v2.toml`，唯一配置文件）是唯一配置入口，不再读取 JSON；CLI 参数（pitch/index_rate/protect/rms_mix_rate/filter_radius/rnd_seed）仍可覆盖配置。配置只描述推理，不含训练字段。解析严格：`[table]` 头、重复键、非有限浮点、未知键、错类型、整数溢出、越界/负值 `sid` 均显式报错；`post_<效果> = true` 而未开 `post_process` 也报错。
- **补齐 Applio 参数，全部接入（每项独立可关）**：`highpass`（默认开）、`f0_autotune` / `f0_autotune_strength`（把 F0 吸附到最近音名，按强度线性混合；音名表为 Applio `note_dict` 的 54 个音 G1..C6）、`proposed_pitch` / `proposed_pitch_threshold`（valid f0 插值中位数算出 up_key，clamp ±12 半音后乘以唱高）、`clean_audio` / `clean_strength`（谱门限降噪）、`post_process`（效果链：reverb / limiter / gain / compressor / delay / lowpass，各效果另有 `post_<效果>` 开关）、`resample_sr`（输出重采样到指定采样率，>0 且 ≥16000 时生效）、`export_format`（WAV/MP3/FLAC 转码；MP3 不支持的非标准采样率先重采样到 48 kHz）、`sid`（说话人 id，写入 generator 的 `ds` 输入；必须 ≥ 0，超出模型说话人数时在模型处显式报错）。除 `highpass` 外默认全部关，不打开时输出与参考一致。
- **范围**：本轮只做离线管线的补全与可调；**实时（里程碑 2）留到下一轮**。`split_audio`（按静音切分）不做。
- **质量不变量**：开启任何参数后，同一输入、同一种子在同一后端上仍 bitwise 确定；同一阶段在后端间仍 B1 阈值内一致；所有参数非法值显式报错（范围/类型），不静默回退。

### 进程内产物缓存与派生表复用（2026-12-19 提案，已拍板）

- **产物常驻**：同一进程内重复构建同一组模型产物（三张图 ContentVec / RMVPE / generator、Faiss index、模型元数据、mel basis）时只加载一次；后续加载复用同一份内存对象，不重新解析文件。键含文件路径、大小、修改时间与（图的）随机种子；任一变化则重新加载。图对象被缓存后其设备常驻权重与小型常量缓存一并跨调用复用。
- **bench 不重复加载**：`bench --scenario realtime` 一次运行内，同一模型文件的三张图只解析一次（阶段计时与流水线口径共用同一份图对象）。
- **派生表复用（与输入无关）**：重采样的滤波器系数按 `(in_sr, out_sr)` 与分数相位缓存并复用，结果与原实现逐位相同；CPU ConvTranspose（1D / 2D）打包后的权重按（权重张量 + 形状 + 属性几何）缓存并复用，结果逐位相同；STFT 的 twiddle/bit-reversal、Hann 窗、F0 的 cents 映射一次性构建并复用；Faiss 检索复用进程级工作线程池（不每次调用新建线程）。
- **不缓存输入相关结果**：特征、hop 输出、音频等依赖输入的结果不进缓存。
- **有界与可失效**：各类缓存条目数有上限；产物缓存与打包权重缓存超出按插入顺序淘汰，resample 相位行超出按最近最少使用淘汰；缓存失效或淘汰后重新计算，结果不变。提供清空进程内缓存的库入口（不新增 CLI 选项）。
- **并发与行为不变**：同一份缓存对象可被多线程同时使用（既有 `Graph` 并发约定不变）；所有 golden、阶段一致性、cpu 确定性、错误语义、`convert`/`bench` 的 CLI 与输出格式不变。

### 实时流式推理引擎（里程碑 2，2026-12-19 提案，已拍板）

- **范围**：持续运行的实时变声引擎；与采集/播放解耦，用**双向 TCP 帧流**传音频（对端可以是 mock 服务、真实采集或合成客户端）。本轮不做音频设备 I/O。
- **帧协议**：一条 TCP 连接双向传帧。每帧头（小端）：magic `IRVC`（4B）、版本 u16、流 id u32、序号 u32、采样率 u32、样本数 u16、保留 u16，后跟 PCM16 单声道样本（`nsamples` × 2B）。入站块按固定块长（`rt_block_ms`，默认 50 ms）推送；服务端按序回推同长度的输出块。服务端检测到丢块/乱序/对端半关闭时显式报错（不静默）。
- **滑动窗 + 重叠保存**：输入进环形缓冲；每跳取一个窗口（`rt_window_ms`，可配），窗口含左上下文与右上下文；输出块为窗口内的 `[W−H−R, W−R)`（`rt_hop_ms` 步长 H、`rt_right_ctx_ms` 右侧上下文 R，默认 50 ms；要求 `hop_ms + right_ctx_ms < window_ms` 且均为 10 ms 倍数），重叠区不输出；窗长、步长、右侧上下文均可由配置调整。步长可在 `[rt_min_hop_ms, rt_max_hop_ms]` 内动态调整（按实测每跳墙钟与延迟余量），默认不启用动态（固定 `rt_hop_ms`）。
- **前端附加上下文**（`rt_front_pad_ms`，默认 200 ms；0 或 ≥20 的 10 ms 倍数）：ContentVec/RMVPE 在窗口两侧各扩展 `rt_front_pad_ms` 的前端 span 上运行（左侧取历史样本，右侧为向前等待的 lookahead 样本），只有窗口本身的帧进入索引/生成器；无附加时前端 span 等于窗口（纯历史上下文对质量无增益，需两侧扩展）。与 `rt_front_ctx_ms` 互斥。
- **跨窗口状态**（会话级，跨 hop 保留）：`NumpyRng` 一次会话一个实例、跨 hop 连续抽样（不得每 hop 重置种子）；VAD（相对噪声底的能量门控：门限是最近 10 s 非静音块 RMS 最小值的倍数，块级双阈值滞回 + 连续计数滞回：连续 2 个语音块开门、连续 4 个非语音块关门，对输入增益不变；每跳按该跳覆盖的输入块记录判决，不看更晚的 lookahead 块）；`post_process` 每个子效果各自状态（reverb 梳状/全通延迟线、delay 延迟线与反馈、limiter/compressor 包络、lowpass 双二阶节状态）逐块连续处理；峰值归一化增益与动态步长用 EMA/滞回逐跳平滑；`formant_smooth` 的 EMA 状态跨窗携带（重叠行沿用上一窗的平滑值，新行从上一窗末行继续）；`proposed_pitch` 的半音偏移用会话累积的 F0 插值中位数（与离线同一估计器，滞回避免逐跳翻转）；`clean_audio` 的逐 bin 噪声底跨窗携带（新窗底噪以权重 0.2 混入）。窗口内重算：ContentVec/RMVPE 特征（以上述前端 span 为输入）、索引检索、protect、pitch 量化、`filter_radius` 中值滤波、`f0_repair`、`f0_autotune`、`rms_mix_rate`、`highpass`、重采样。
- **平滑**：重叠保存（每跳只输出窗口的 `[W−H−R, W−R)`）；相邻跳输出块边界进行线性交叉淡化（取前一窗尾段与当前窗头段在重叠处的加权混合，长度 `F = min(C, H, R)`）；参数类（步长、VAD 判定、归一化增益）用滞回/EMA，避免逐跳抖动。
- **生命周期**：预热（模型加载/首次 Vulkan 管线构建/线程池，使用独立临时会话）在接连接前完成；持续运行直到停止信号；收到停止后处理完在途 hop 并推完剩余出站块；错误显式上抛。
- **门禁（用户明确的最重要指标）**：
  - **长时压测**：持续推流 1 小时（`--ignored` 长档；短档 2 min 常规回归），mock 客户端按实时速度推送。统计 **P95 端到端延迟**（入站时间戳 → 对应出站块发送）与 **分块堆积量**（环形缓冲内待处理样本/块数）；**堆积超过 3 s 音频（10 个 300 ms 分片，`rt_backlog_limit_ms`）时直接 panic**（门禁不通过）。
  - **延迟 P95 ≤ 0.9 × `rt_window_ms`**（窗长百分比门禁，如 500 ms 窗 → 450 ms、1200 ms 窗 → 1080 ms）；稳定运行无丢块/乱序；错误显式返回。
  - **实时音质**：同一输入（`../real-test.wav`，重采样到 `sample_rate`）下，流式输出对齐段相对离线 `convert` 输出：包络（20 ms RMS 帧）Pearson `≥ 0.90`、F0（自相关，voiced 帧）对数相关 `≥ 0.65`、F0 中位相对误差 `≤ 0.02`、voiced 帧 `≥ 100`（`realtime_quality.rs`）。门禁在固定校准参数档测（`pitch=0`、`index_rate=0.75`、`protect=0.33`、`filter_radius=3`、`highpass=true`，并显式关 `f0_autotune`/`proposed_pitch`/`clean_audio`/`rt_vad`；阈值在该档标定；窗参数仍取配置）：实测 `env_r=0.9294`、`f0_r=0.6822`、`f0_med_rel_err=0.0062`、`voiced=372`。默认参数档（`pitch=9/index_rate=0.5/protect=0.2`）：高移调下 F0 相关度自然下降，故不用于 F0 相关阈值判定。
  - 默认实时配置：1200 ms 窗 / 400 ms 步 / 右侧上下文 50 ms / 前端附加 200 ms；其它窗步配置可由 `rt_*` 调整（实测 500/250 右 50 前端附加 0：`env_r=0.8883`、`f0_r=0.6136`；300/100 右 100：`env_r=0.8718`、`f0_r=0.5704`）。
  - **前端增量复用**（`rt_front_ctx_ms`，默认 0 = 整窗重算，与 `rt_front_pad_ms > 0` 互斥）：>0 时每跳仅对窗口尾部 `rt_front_ctx_ms + rt_hop_ms` span 跑 ContentVec/RMVPE，尾部 hop 帧滚动追加进窗口帧缓冲；实测收益 ~1–4%（前端成本由每节点固定开销主导）且包络相关从 0.8718 降到 0.8327（300/100 口径），故默认关闭、可选开启。

### 实时客户端与虚拟声卡（2026-12-19 提案，已拍板）

- **范围**：采集麦克风 → TCP 帧流送 `irvc-v2 serve` → 回推音频播放到虚拟声卡设备（其他应用把它当麦克风）；Linux 先行（本机验证），Windows 随后移植；不做音频设备枚举 UI，不做多连接，不做 UDP。
- **传输**：TCP，复用服务端 22 字节帧协议（`irvc_pipeline::realtime::frame`）；`TCP_NODELAY`；客户端按 `rt_block_ms`（默认 50 ms）墙钟节拍推块，不一次灌整段（否则触发服务端 3 s 堆积门禁 panic）；收帧与发送并发线程；服务端断开/帧错误显式返回错误退出非零。
- **客户端重采样**：采集设备采样率（默认 48000）→ 模型 `sample_rate`（40000）在客户端做（`irvc_pipeline::resample::resample`，按块完成，保留相位表）；回推音频由模型采样率 → 播放设备采样率同样在客户端完成；帧头 sample_rate 恒为模型采样率（与服务端校验一致）。
- **音频 I/O 后端（Linux）**：PulseAudio/PipeWire 协议（`libpulse-simple` FFI）默认：采集 `pa_simple_read` 读 s16le 单声道 `client_dev_rate` → f32；播放 `pa_simple_write` 写回；设备名取配置的 `client_capture` / `client_playback`（空串用默认源/sink）。无音频设备的环境支持文件模式 `client_input_wav` / `client_output_wav` 非空（同节拍、同换算，用于无桌面验证与 CI）。
- **虚拟声卡（现成，不自研驱动）**：Linux 用 PipeWire/PulseAudio `module-null-sink`（`pactl load-module module-null-sink sink_name=irvc_vout`）：配置 `client_playback = "irvc_vout"`，其他应用选择该 sink 的 monitor `irvc_vout.monitor` 作为麦克风；文档给出命令与 `pactl` 校验。Windows 侧计划用 VB-CABLE（`CABLE Input` 播放 / `CABLE Output` 作麦克风），本轮不做。
- **延迟**：客户端只加采集块（默认 10–20 ms）+ 发送节拍对齐（≤ 一个块）+ 播放缓冲（默认 3 × 20 ms 设备块）；报告端到端（采集时间戳 → 播放写出的样本）P95 与丢块计数；不设服务端之外的新延迟门禁。
- **CLI 与配置**：`irvc-v2-client [--config <toml>]`（默认仓根 `irvc-v2.toml`，与 `serve` 共用同一份配置；`IRVC_V2_CONFIG` 可改）；所有客户端参数从该 TOML 的 `client_*` 键读取（见配置节），不再有逐项命令行标志；成功结束打印 `ok: frames_sent=<n> frames_recv=<n> out_samples=<n>`。
- **库接口**：新 crate `irvc-client`（bin `irvc-v2-client`）：`link`（TCP 收发与节拍）、`audio`（Linux Pulse 采集/播放 + WAV 文件后端）、`cli`（参数解析）。不依赖 `irvc-pipeline` 推理部分，只依赖 `irvc-pipeline::realtime::frame`、`resample` 与 `irvc-core`（实际通过 path 依赖 `irvc-pipeline`，接受它的编译依赖）。
- **不变量**：客户端不修改服务端协议与 `serve`；错误通过返回值传到 `main` 并退出非零；发送块长与 `rt_block_ms` 一致；WAV 文件模式端到端与真实设备路径共用同一 link 与重采样代码。

### 性能与质量
- 质量门禁（参考输入 `fixtures/golden/test_input.wav`，参数 `irvc-v2.toml`）：输出 WAV 相对 `fixtures/golden/linxi_onnx_test.wav` 满足 `max_abs_diff < 0.05`、`SNR ≥ 20 dB`、`pearson_r ≥ 0.98`。`cpu`、`hybrid`、`vulkan` 后端组合都必须通过。
- 阶段一致性：`feats_raw`、`feats`、`out_pre_rms` 相对 golden 满足 B1 阈值（`max_abs_diff < 0.05`、`SNR ≥ 20 dB`、`r ≥ 0.98`）；`pitchf` 以 Hz 为单位相对误差 ≤ 0.1%；`pitch` 整数帧不允许不一致。
- 性能门禁（实时口径：0.33 s 窗 / 每 hop；`bench --scenario realtime` 输出各阶段耗时、hop 墙钟与流水线 hop 墙钟；同机 12 核 taskset）：
  - 窗口形状：ContentVec 5280 样本（16 kHz）、RMVPE T=64、Generator T=34；
  - 阶段级 hop 墙钟（front + generator，串行口径）：`cpu` ≤ 200 ms、`hybrid` ≤ 90 ms、`vulkan` ≤ 90 ms；
  - 流水线 hop 墙钟（`pipe_hop_ms`，跨 hop 重叠口径）：`cpu` ≤ 180 ms、`hybrid` ≤ 50 ms、`vulkan` ≤ 50 ms。

## 接口

### CLI
```
irvc-v2 serve [--config <toml>] [--listen <addr:port>] [--backend cpu|vulkan|hybrid|auto]
              [--once] [--duration-ms <n>] [--model-dir <d>] [--share-dir <d>]
```
实时 TCP 帧流服务：监听 `--listen`（默认 `127.0.0.1:17600`），接受一条客户端连接，持续推理并回推输出帧，直到对端关闭或收到停止信号（`--duration-ms` 限定时长，`--once` 处理一条连接后退出；默认常驻，客户端断开后回到等待下一连接）。每条连接使用全新会话状态（不继承上一连接的 RNG/formant/降噪底/增益/效果状态）。预加载与预热在监听前完成。参数从 `--config`（默认 `irvc-v2.toml`）读取，窗长/步长等 `rt_*` 键可配。启动时打印 `listening <addr>`，每个连接前打印 `waiting for client on <addr>`，断开时打印 `client disconnected: frames_in=<n> frames_out=<n> p95_latency_ms=<f> max_backlog_ms=<f>`，结束时打印 `ok: frames=<n> p95_latency_ms=<f> max_backlog_ms=<f>`。

```
irvc-v2 convert --input <wav> --output <wav>
    [--model-dir <dir>]        # 默认 ../output_model/onnx/linxi
    [--share-dir <dir>]        # 默认 ../deploy/onnx-e2e
    [--config <toml>]          # 默认 irvc-v2.toml
    [--backend cpu|vulkan|hybrid|auto]   # 默认 auto
    [--index-rate <f32>] [--protect <f32>] [--pitch <i32>]
    [--rms-mix-rate <f32>] [--filter-radius <u32>]
    [--rnd-seed <u64>]
```
成功时输出一行：`ok: rtf=<f> total_ms=<ms> backend=<name> output=<path>`。

```
irvc-v2 bench [--model-dir <dir>] [--share-dir <dir>] [--config <toml>]
    [--backend cpu|vulkan|hybrid|auto]
    [--scenario realtime]
    [--window-samples <n>] [--frames <T>] [--rmvpe-frames <n>] [--reps <n>]
```
输出每个阶段与后端的耗时与 GFLOP/s；`--scenario realtime` 额外输出阶段级 hop 墙钟（`hop_ms`/`front_ms`/`generator_ms`/`rtf`/`gate=pass|over-budget`）与跨 hop 流水线口径（`pipe_hop_ms`/`pipe_rtf`/`pipe_gate`）。流水线口径需要加载完整管线（`--config`，默认 `irvc-v2.toml`，可被环境变量 `IRVC_V2_CONFIG` 覆盖），因此需要模型、fixtures 与索引可用。两种口径的定义：阶段级 = `max(contentvec, rmvpe) + generator`（各阶段取 `reps` 次最优）；流水线 = 稳定期相邻 hop 完成间隔的均值。

### 配置（`irvc-v2.toml`）

- 唯一配置文件，默认路径 `irvc-v2.toml`（`--config` 或 `IRVC_V2_CONFIG` 可改）。旧 JSON 配置不再读取。
- 字段（未给出的取默认值）：
  - `pitch = 9`（半音，整数；默认提升音高）
  - `f0_method = "rmvpe"`（仅支持 rmvpe，其余显式报错）
  - `sample_rate = 40000`（模型输出采样率，与 `model.toml` 一致）
  - `index_rate = 0.5`（[0,1]）
  - `protect = 0.2`（[0,1]）
  - `rms_mix_rate = 0.25`（[0,1]）
  - `filter_radius = 5`（≥3 时须为奇数）
  - `f0_repair = true`（F0 跳变修复开关）
  - `formant_smooth = 0.6`（[0,1]，特征时间轴 EMA 平滑强度，0 = 关）
  - `refine_passes = 0`（0..=5，离线迭代精修次数，0 = 关）
  - 默认组合（`combo2_p02` 听感选定 + 咬字清晰度调整）：`pitch=9`、`index_rate=0.5`、`protect=0.2`、`filter_radius=5`、`f0_repair=true`、`formant_smooth=0.6`、`refine_passes=0`。
  - `rnd_seed = 42`
  - `highpass = true`（DC 阻断开关，默认开）
  - `f0_autotune = false`、`f0_autotune_strength = 1.0`（[0,1]）
  - `proposed_pitch = false`、`proposed_pitch_threshold = 155.0`（Hz）
  - `clean_audio = false`、`clean_strength = 0.5`（[0,1]）
  - `model_dir = ""`（模型目录；空串 = 用 `--model-dir` / `IRVC_V2_MODEL_DIR` / 默认 `../output_model/onnx/linxi`；优先级 CLI `--model-dir` > 本键 > 环境变量 > 默认）
  - `model_path = ""`（生成器 ONNX 路径，覆盖 `model.toml` 的 `model_path`；空串 = 用 `model.toml`；相对路径相对 `model_dir`）
  - `index_path = ""`（Faiss 索引路径，覆盖 `model.toml` 的 `index_path`；空串 = 用 `model.toml`；相对路径相对 `model_dir`；`index_rate = 0` 时不加载）
  - `post_process = false`（效果链开关；子项见设计）
  - `post_lowpass = false`、`post_lowpass_hz = 8000.0`（末尾二阶 Butterworth 低通，>0 且 < `sample_rate / 2`；需 `post_process = true`）
  - `resample_sr = 0`（0 沿用 `sample_rate`；>0 且 ≥16000 时重采样输出）
  - `export_format = "WAV"`（WAV/MP3/FLAC）
  - `sid = 0`（多说话人 id；单人模型接受但无影响）
  - 实时（里程碑 2）：`rt_window_ms = 1200`、`rt_hop_ms = 400`（窗长与步长；`hop_ms + right_ctx_ms < window_ms`）、`rt_right_ctx_ms = 50`（输出块右侧上下文；10 ms 倍数）、`rt_front_ctx_ms = 0`（前端增量复用的上下文长度；0 = 每跳整窗重算；>0 时须 `≤ rt_window_ms − rt_hop_ms`，与 `rt_front_pad_ms` 互斥）、`rt_front_pad_ms = 200`（前端两侧附加上下文；0 或 ≥20 的 10 ms 倍数）、`rt_block_ms = 50`（入站/出站块长）、`rt_min_hop_ms = 0`、`rt_max_hop_ms = 0`（动态步长范围；0 表示固定步长）、`rt_vad = true`、`rt_vad_threshold_low = 2.0`、`rt_vad_threshold_high = 4.0`（默认开启 VAD 门控：门限是最近 10 s 非静音块 RMS 最小值的倍数，须满足 `low > 1`；块级双阈值滞回，零交叉率 > 0.5 判非语音；连续 2 个语音块开门、连续 4 个非语音块关门；每跳的语音判定取该跳覆盖输入块的记录（不受更晚的 lookahead 块影响）；未判为语音的跳输出零、不进生成器；对输入增益不变）、`rt_backlog_limit_ms = 3000`（堆积门禁）、`rt_listen = "127.0.0.1:17600"`
  - 客户端（`irvc-v2-client` 与 `serve` 共用此文件）：`client_server = "127.0.0.1:17600"`（服务端地址）、`client_capture = "@DEFAULT_SOURCE@"`（空串 = 用默认源；PulseAudio source 名）、`client_playback = "@DEFAULT_SINK@"`（空串 = 用默认 sink；虚拟声卡 sink 名）、`client_dev_rate = 48000`（>0，设备采样率）、`client_dev_block_ms = 20`（>0，设备读写块长）、`client_input_wav = ""`（非空 = WAV 文件模式输入）、`client_output_wav = ""`（非空 = 写 WAV 而不是播放）、`client_duration_ms = 0`（0 = 不限）、`client_stream_id = 1`、`client_input_gain = 1.0`（>0 且有限，采集样本在发送前的线性增益）；模型采样率与发送块长复用同一文件的 `sample_rate` 与 `rt_block_ms`（保证与 `serve` 一致）。
- 非法值（越界、错类型、未知键）显式报错，不静默回退。

### 库接口（概念；具体签名在设计定）
- `Backend`：后端能力枚举（CPU / Vulkan）与构造入口；
- `Pipeline`：按阶段装配的离线和流式管线，构造时接收参数、模型路径与每阶段的后端选择；
- `Error` 枚举：覆盖 IO、参数、模型加载、维度、后端不可用、推理失败，全部通过 `Result` 返回。

## 不变量
- 输出长度与输入在输出采样率下的长度一致；输出采样率 = `resample_sr`（>0 时）否则 `sample_rate`；按 `export_format` 写 WAV（f32）/ FLAC / MP3。
- 同一输入、同一参数、同一种子：`cpu` 多次运行结果 bitwise 相同；`vulkan` 多次运行在质量门禁阈值内一致。
- 后端之间在同一阶段输出在 B1 阈值内一致。
- 错误只沿返回值传播，不吞掉、不静默默认值。
- 计算内核读取现有 `.onnx` 的 initializer 权重，不依赖任何通用 ONNX 运行时。
- CPU 与 GPU 后端可并行执行互不阻塞（同步由管线负责，不靠全局串行）；同一 `VulkanBackend` 可在多个线程上并发使用：每线程绑定自己的执行上下文（独立队列/命令缓冲/栅栏/描述符池），设备共享态只在槽表、管线首次构建等短临界区加锁。

## 不做（v1）
- 不做实时麦克风/扬声器链路（里程碑 2）。
- 不做 `split_audio` 静音切分。
- 不做 UI、HTTP/WebSocket 服务、分布式客户端/服务端；实时传输仅为双向 TCP 帧流。
- 不做通用 ONNX 模型支持（只支持 RVC v2 固定架构 + 现有导出权重）。
- 不做量化（FP32 首版）、不训练模型、不做 NPU。
- 不兼容已删除旧项目 `Iridium-RVC-rs` 的 crate/配置/CLI。

## 落地后改纲要的句子
- 「现状」加载与性能数值：补进程内产物缓存（重复构建管线不再重读模型/index）与派生表缓存（resample 相位表、deconv 打包、FFT/cents 表、index 线程池）的实测前后数值。
- 「模块」节：`irvc-pipeline` 增加进程内产物缓存与 resample 相位表；`irvc-cpu` 增加 deconv 打包缓存与通用并行分块；`irvc-cli` bench 复用缓存图对象。
- 「现状」性能与质量段：加入实时流式引擎的压测数值（P95 延迟、最大堆积、三组窗/步配置的每跳墙钟与吞吐）。
- 「模块」节：新增实时模块（帧协议、环形缓冲、滑动窗调度、跨窗状态容器、VAD、mock 对端）与 `serve` CLI。
- 「未决」节：删掉「实时链路（里程碑 2）尚未开始」与相关条目。
- 「不做（v1）」已改：实时仅做 TCP 帧流，不做音频设备 I/O。
