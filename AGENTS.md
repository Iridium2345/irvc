# AGENTS.md — Iridium-RVC-v2

## Build / lint / test

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --release
cargo test                       # fast unit tests (no models)
cargo test -- --ignored          # golden/parity tests (need models, see env)
cargo test -p irvc-core --test scale_limits   # scale-limit gate (included in cargo test)
```

Golden tests need:
- `IRVC_V2_MODEL_DIR` — default `../output_model/onnx/linxi`
- `IRVC_V2_SHARE_DIR` — default `../deploy/onnx-e2e`
- `IRVC_V2_FIXTURES` — default `fixtures/golden`

## Conventions

- Code, comments, logs, errors: English. Docs (`docs/*.md`): Chinese.
- No silent fallbacks: missing config/model/weights or unavailable backend → explicit error.
- Scale limits (enforced by the `scale_limits` gate test): file ≤ 250 lines, function ≤ 50 lines, parameters ≤ 5 excluding the `self` receiver (structures/builders when exceeded).
- No ONNX Runtime / wgpu / IREE / OpenVINO dependencies: weights are read from `.onnx` initializers with the in-tree protobuf wire parser.
- Backend boundaries live in `crates/irvc-backend`; CPU kernels in `crates/irvc-cpu`; Vulkan kernels in `crates/irvc-vulkan`.
- Tests must fail when the property under test fails (no vacuous assertions).

## Workspace layout

- `crates/irvc-core` — tensor, dtype, error types.
- `crates/irvc-onnx` — minimal protobuf wire reader for `.onnx`.
- `crates/irvc-backend` — backend trait and placement types.
- `crates/irvc-cpu` — AVX-512/AVX2/scalar kernels.
- `crates/irvc-vulkan` — Vulkan compute backend (SPIR-V shaders).
- `crates/irvc-graph` — ONNX graph executor over backends.
- `crates/irvc-pipeline` — RVC offline stages (audio, mel/f0, index, generator, post).
- `crates/irvc-cli` — `irvc-v2` binary.
- `fixtures/` — golden tensors and IO fixtures (read-only).
- `scripts/` — reference Python export scripts (read-only).
