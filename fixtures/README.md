# 测试 Fixtures

> 模型包规范：`../output_model/onnx/linxi/model.toml`；`index_path` 省略表示无索引。

| 文件 | 说明 |
|------|------|
| `linxi_contentvec_io.json` | ContentVec ONNX I/O（`scripts/export_onnx_io.py`） |
| `linxi_rmvpe_io.json` | RMVPE ONNX I/O |
| `linxi_generator_io.json` | 生成器 ONNX I/O（与 `model.toml [onnx]` 交叉校验） |
| `golden/test_input.wav` | 参考输入，源：`deploy/onnx-e2e/test_input.wav` |
| `golden/feats_raw.npy` | ContentVec 输出（未 index 混合） |
| `golden/feats.npy` / `pitch.npy` / `pitchf.npy` | 阶段 golden（`feats.npy` 含 `index_rate` 混合） |
| `golden/stage_meta.json` | 阶段元数据 |
| `golden/linxi_onnx_test.wav` | 全链 golden（`scripts/export_wav_golden.py`，float32 WAV） |
| `golden/rnd.npy` | 生成器 `rnd` 张量（与 `rnd_seed` 对齐） |
| `golden/irvc-v2.toml` | 推理配置快照（唯一配置文件，含 `protect`, `rms_mix_rate`, `rnd_seed`, `highpass` 等） |

同步命令：

```bash
./Iridium-RVC-v2/scripts/sync_golden_fixtures.sh
```

测试环境变量：

- `IRVC_V2_MODEL_DIR` — 模型根目录（默认 `../output_model/onnx/linxi`）
- `IRVC_V2_SHARE_DIR` — 共享 ONNX 目录（默认 `../deploy/onnx-e2e`）
- `IRVC_V2_FIXTURES` — golden 夹具目录（默认 `fixtures/golden`）
