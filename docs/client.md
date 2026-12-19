# 实时客户端 `irvc-v2-client`

采集麦克风 → TCP 帧流送 `irvc-v2 serve` → 把变声后的音频播放到虚拟声卡设备（其他应用把它当麦克风）。
Linux 使用 PulseAudio/PipeWire 的 `libpulse-simple`；无音频设备时可用 WAV 文件模式。

## 使用（Linux）

服务端（另开一个终端）：

```bash
irvc-v2 serve --backend hybrid --config irvc-v2.toml
```

### 虚拟声卡（现成，PipeWire/PulseAudio null-sink）

```bash
pactl load-module module-null-sink sink_name=irvc_vout sink_properties=device.description=irvc_vout
```

客户端把变声结果播放到 `irvc_vout`，通话/会议软件把输入麦克风选为 **Monitor of irvc_vout**（`irvc_vout.monitor`）：

```bash
irvc-v2-client --capture <真实麦克风 source> --playback irvc_vout
```

`--capture` 缺省用 `@DEFAULT_SOURCE@`，`--playback` 缺省用 `@DEFAULT_SINK@`（此时请用 `--playback irvc_vout`）。
`pactl list short sources` 查看 source 名；`pactl list short sinks` 查看 sink 名。要撤掉虚拟声卡：`pactl unload-module <id>`（id 由 `pactl load-module` 输出）。

### WAV 文件模式（无设备验证 / 排障）

```bash
# 服务端用 --once 处理一条连接后退出
irvc-v2 serve --backend hybrid --once &
irvc-v2-client --input-wav ../real-test.wav --output-wav /tmp/out_48k.wav
```

客户端按实时节拍推送（每 50 ms 一块），输出为设备采样率（默认 48 kHz）的 WAV。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--server` | `127.0.0.1:17600` | 服务端地址（与 `serve --listen` 一致） |
| `--capture` | `@DEFAULT_SOURCE@` | PulseAudio 采集设备（麦克风或某个 source 名） |
| `--playback` | `@DEFAULT_SINK@` | PulseAudio 播放设备（虚拟声卡 sink 名） |
| `--sample-rate` | `40000` | 模型采样率（须与服务端一致） |
| `--block-ms` | `50` | 发送块长，须与服务端 `rt_block_ms` 一致 |
| `--dev-rate` | `48000` | 设备采样率（客户端负责 48k↔40k 重采样） |
| `--dev-block-ms` | `20` | 设备读写块长 |
| `--input-wav <in>` | — | 用 WAV 文件代替麦克风采集 |
| `--output-wav <out>` | — | 把回推音频写成 WAV（设备采样率）而不是播放 |
| `--duration-ms <n>` | — | 采集时长（毫秒）；缺省持续运行直到出错或 Ctrl-C |
| `--stream-id` | `1` | 帧头流 id（单连接固定 1） |

成功结束打印一行：`ok: frames_sent=<n> frames_recv=<n> out_samples=<n> max_send_lag_ms=<f>`。
错误（连不上服务端、服务端中途断开、Pulse 打开/读写失败、未知参数）打印 `error: ...` 并退出码 1。

## 延迟与注意

- 延迟主要是服务端窗口（默认 `rt_window_ms=1200`，P95 实测约 0.9 s），客户端只加采集块（20 ms）+ 发送对齐（≤ 50 ms）+ 播放缓冲（设备端）。
- 客户端必须按 `rt_block_ms` 节拍推块（`link` 内按墙钟睡眠对齐），不能一次灌整段，否则服务端积压超过 `rt_backlog_limit_ms` 会 panic。
- 客户端不做多连接（服务端 `serve` 单连接）；TCP 使用 `TCP_NODELAY`；不做 UDP。
- 目前设备 I/O 只在 Linux 实现（PulseAudio FFI）。Windows 计划用 WASAPI（`windows` crate）+ VB-CABLE 作为虚拟声卡（见 `docs/design.md` 客户端一节）。

## 构建

```bash
cargo build --release -p irvc-client
# 二进制：target/release/irvc-v2-client
```
