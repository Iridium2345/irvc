# 规格：Iridium-RVC-v2 离线变声管线与计算后端抽象

> 状态：已确认（2026-12-18）。

## 行为

### 离线变声（里程碑 1）
- 输入：单声道 WAV（任意采样率）；输出：单声道 WAV，采样率 = 模型 `sample_rate`（linxi 为 40000 Hz），输出样本数与输入在目标采样率下的样本数一致。
- 管线按以下顺序执行，与参考实现（`scripts/export_wav_golden.py` 记录的 `tts-with-rvc-onnx` 链路）行为一致：
  1. 输入重采样到目标采样率；
  2. 反射填充（3 s）；
  3. ContentVec（16 kHz）：重采样到 16 kHz → 16 kHz 反射填充 → 编码器 → 时间轴 ×2 上采样得到 `feats[T, 768]`；
  4. RMVPE：40 kHz 反射填充窗口 → STFT log-mel（`mel_basis_htk`）→ 模型 → salience 解码 → 中值滤波（`filter_radius`）得到 `pitchf`；按 `pitch` 半音偏移并量化得到 `pitch`（1..255）；
  5. 索引混合：`index_rate > 0` 且模型带索引时，用 Faiss 索引检索最近邻并按 `1/(d²+1e-8)` 加权，按 `feats = (1-rate)·feats + rate·blended` 混合 `feats`；
  6. pitch 对齐到 `feats` 帧数（长度不足用末值/线性插值补齐，过长截断）；
  7. `protect`：`pitchf <= 0` 的行乘以 `protect`；
  8. 生成器：输入 `phone[1,T,768]`、`phone_lengths[1]`、`pitch[1,T]`、`pitchf[1,T]`、`ds[1]`、`rnd[1,192,T]`，输出 `audio[1,1,T*400]`；
  9. 去掉 3 s 填充、按输入长度裁剪；
  10. RMS 混合（`rms_mix_rate`）与峰值归一化（`/ (max/0.99)` 若 `>1`）。
- `rnd` 噪声由种子生成（`rnd_seed`）；给定夹具 `rnd.npy` 内容一致时结果与参考一致。
- 参数来源：`fixtures/golden/params.json` 或 CLI 参数覆盖；模型元数据来自 `output_model/onnx/linxi/model.toml`。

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
- **CPU 前端权重流式内核**：matmul/gemm/conv 对权重流式读取一次、并行切分覆盖可用线程；与旧实现的值差在 parity 容差内（浮点舍入）；同后端两次运行 bitwise 相同仍成立。
- **Vulkan 批次与宿主边界**：设备批容量不再受 64 个描述符集截断；剩余宿主边界节点（BatchNormalization、Where/Split/Equal/CumSum/RandomNormalLike、ConstantOfShape 等）在设备执行或在图加载期预计算；设备路径输出与宿主路径在 B1 阈值内一致。
- **同图 CPU/GPU 并行**：`hybrid` 下 generator 的大算子在 CPU 与 GPU 之间按输出块数据并行执行；结果在 B1 阈值内一致；无静默回退。

### 性能与质量
- 质量门禁（参考输入 `fixtures/golden/test_input.wav`，参数 `params.json`）：输出 WAV 相对 `fixtures/golden/linxi_onnx_test.wav` 满足 `max_abs_diff < 0.05`、`SNR ≥ 20 dB`、`pearson_r ≥ 0.98`。`cpu`、`hybrid`、`vulkan` 后端组合都必须通过。
- 阶段一致性：`feats_raw`、`feats`、`out_pre_rms` 相对 golden 满足 B1 阈值（`max_abs_diff < 0.05`、`SNR ≥ 20 dB`、`r ≥ 0.98`）；`pitchf` 以 Hz 为单位相对误差 ≤ 0.1%；`pitch` 整数帧不允许不一致。
- 性能门禁（实时口径：0.33 s 窗 / 每 hop；`bench --scenario realtime` 输出各阶段耗时、hop 墙钟与流水线 hop 墙钟；同机 12 核 taskset）：
  - 窗口形状：ContentVec 5280 样本（16 kHz）、RMVPE T=64、Generator T=34；
  - 阶段级 hop 墙钟（front + generator，串行口径）：`cpu` ≤ 200 ms、`hybrid` ≤ 90 ms、`vulkan` ≤ 90 ms；
  - 流水线 hop 墙钟（`pipe_hop_ms`，跨 hop 重叠口径）：`cpu` ≤ 180 ms、`hybrid` ≤ 50 ms、`vulkan` ≤ 50 ms。

## 接口

### CLI
```
irvc-v2 convert --input <wav> --output <wav>
    [--model-dir <dir>]        # 默认 ../output_model/onnx/linxi
    [--share-dir <dir>]        # 默认 ../deploy/onnx-e2e
    [--params <json>]          # 默认 fixtures/golden/params.json
    [--backend cpu|vulkan|hybrid|auto]   # 默认 auto
    [--index-rate <f32>] [--protect <f32>] [--pitch <i32>]
    [--rms-mix-rate <f32>] [--filter-radius <u32>]
    [--rnd-seed <u64>]
```
成功时输出一行：`ok: rtf=<f> total_ms=<ms> backend=<name> output=<path>`。

```
irvc-v2 bench --model-dir <dir> --share-dir <dir>
    [--backend cpu|vulkan|hybrid]
    [--scenario realtime]
    [--window-samples <n>] [--frames <T>] [--rmvpe-frames <n>] [--reps <n>]
```
输出每个阶段与每个后端的耗时与 GFLOP/s；`--scenario realtime` 额外输出 hop 墙钟（`hop_ms`/`front_ms`/`generator_ms`/`rtf`/`gate=pass|over-budget`）与跨 hop 流水线墙钟（`pipe_hop_ms`/`pipe_rtf`/`pipe_gate`）。

### 库接口（概念；具体签名在设计定）
- `Backend`：后端能力枚举（CPU / Vulkan）与构造入口；
- `Pipeline`：按阶段装配的离线和流式管线，构造时接收参数、模型路径与每阶段的后端选择；
- `Error` 枚举：覆盖 IO、参数、模型加载、维度、后端不可用、推理失败，全部通过 `Result` 返回。

## 不变量
- 输出长度与输入在目标采样率下的长度完全一致。
- 同一输入、同一参数、同一种子：`cpu` 多次运行结果 bitwise 相同；`vulkan` 多次运行在质量门禁阈值内一致。
- 后端之间在同一阶段输出在 B1 阈值内一致。
- 错误只沿返回值传播，不吞掉、不静默默认值。
- 计算内核读取现有 `.onnx` 的 initializer 权重，不依赖任何通用 ONNX 运行时。
- CPU 与 GPU 后端可并行执行互不阻塞（同步由管线负责，不靠全局串行）。

## 不做（v1）
- 不做实时麦克风/扬声器链路（里程碑 2）。
- 不做 UI、HTTP/WebSocket 服务、分布式客户端/服务端。
- 不做通用 ONNX 模型支持（只支持 RVC v2 固定架构 + 现有导出权重）。
- 不做量化（FP32 首版）、不训练模型、不做 NPU。
- 不兼容已删除旧项目 `Iridium-RVC-rs` 的 crate/配置/CLI。

## 落地后改纲要的句子
- 无（新项目；规格确认后创建纲要）。
