# 实时客户端 `irvc-v2-client`

采集麦克风 → TCP 帧流送 `irvc-v2 serve` → 把变声后的音频播放到虚拟声卡设备（其他应用把它当麦克风）。
Linux 使用 PulseAudio/PipeWire 的 `libpulse-simple`；无音频设备时可用 WAV 文件模式。
客户端没有逐项命令行参数：全部设置从与 `serve` 共用的 TOML 配置读取（`--config <toml>`，默认仓根 `irvc-v2.toml`，`IRVC_V2_CONFIG` 可改）。

## 使用（Linux）

服务端（另开一个终端）：

```bash
irvc-v2 serve --backend hybrid --config irvc-v2.toml
```

### 虚拟声卡（现成，PipeWire/PulseAudio null-sink）

```bash
pactl load-module module-null-sink sink_name=irvc_vout sink_properties=device.description=irvc_vout
```

在 `irvc-v2.toml` 里把 `client_playback` 改成 `irvc_vout`（`client_capture` 留 `@DEFAULT_SOURCE@` 用默认麦克风），通话/会议软件把输入麦克风选为 **Monitor of irvc_vout**（`irvc_vout.monitor`）：

```bash
irvc-v2-client --config irvc-v2.toml
```

`pactl list short sources` 查看 source 名；`pactl list short sinks` 查看 sink 名。要撤掉虚拟声卡：`pactl unload-module <id>`（id 由 `pactl load-module` 输出）。

### WAV 文件模式（无设备验证 / 排障）

在配置里设置 `client_input_wav` 与 `client_output_wav`（路径用绝对路径或相对当前目录）：

```toml
client_input_wav = "../real-test.wav"
client_output_wav = "/tmp/out_48k.wav"
```

```bash
# 服务端用 --once 处理一条连接后退出
irvc-v2 serve --backend hybrid --once &
irvc-v2-client --config irvc-v2.toml
```

客户端按实时节拍推送（每 `rt_block_ms` 一块），输出为设备采样率（`client_dev_rate`，默认 48 kHz）的 WAV。

## 配置键（与 `serve` 共用 `irvc-v2.toml`）

| 键 | 默认 | 说明 |
|---|---|---|
| `client_server` | `"127.0.0.1:17600"` | 服务端地址（与 `serve --listen` 一致） |
| `client_capture` | `"@DEFAULT_SOURCE@"` | PulseAudio 采集设备（麦克风或 source 名）；空串 = 默认源 |
| `client_playback` | `"@DEFAULT_SINK@"` | PulseAudio 播放设备（虚拟声卡 sink 名）；空串 = 默认 sink |
| `client_dev_rate` | `48000` | 设备采样率（>0；客户端负责 48k↔40k 重采样） |
| `client_dev_block_ms` | `20` | 设备读写块长（>0） |
| `client_input_wav` | `""` | 非空 = 用 WAV 文件代替麦克风采集 |
| `client_output_wav` | `""` | 非空 = 把回推音频写成 WAV 而不是播放 |
| `client_duration_ms` | `0` | 采集时长（毫秒）；0 = 持续运行直到出错或 Ctrl-C |
| `client_stream_id` | `1` | 帧头流 id（单连接固定 1） |
| `client_input_gain` | `1.0` | 采集样本在发送前的线性增益（>0）；麦克风电平很低时调大（如 `10.0`）并看客户端结束时的低电平提示 |

客户端启动时若服务端尚未监听，会在 10 秒内每 100 ms 重试连接（先开客户端后开服务端同样可以连上），超时后报 `error: io: connect ...`。

`serve` 默认常驻：一个客户端断开后回到 `waiting for client on <addr>` 等待下一个连接，每条连接使用全新的会话状态；`serve --once` 则处理一条连接后退出。

模型采样率与发送块长复用同一份配置的 `sample_rate` 与 `rt_block_ms`（保证与 `serve` 一致，无需重复填写）。

成功结束打印一行：`ok: frames_sent=<n> frames_recv=<n> out_samples=<n> max_send_lag_ms=<f>`；采集峰值过低时会额外在 stderr 提示调大 `client_input_gain` 或麦克风音量。
错误（连不上服务端、服务端中途断开、Pulse 打开/读写失败、配置未知键/越界值、未知命令行参数）打印 `error: ...` 并退出码 1。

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
