#!/usr/bin/env bash
# Copy deploy/onnx-e2e golden assets to fixtures/golden/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
E2E="${ROOT}/deploy/onnx-e2e"
OUT="${ROOT}/Iridium-RVC-v2/fixtures/golden"
mkdir -p "$OUT"
cp -f "${E2E}/test_input.wav" "${OUT}/test_input.wav"
"${ROOT}/deploy/onnx-e2e/.venv/bin/python" "${ROOT}/Iridium-RVC-v2/scripts/export_stage_golden.py"
"${ROOT}/deploy/onnx-e2e/.venv/bin/python" "${ROOT}/Iridium-RVC-v2/scripts/export_wav_golden.py"
echo "Synced golden fixtures to ${OUT}"
