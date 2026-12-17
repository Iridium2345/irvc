#!/usr/bin/env python3
"""Export ONNX I/O metadata from ORT for Rust stage fixtures (do not hand-edit JSON)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    import onnxruntime as ort
except ImportError:
    print("onnxruntime required: pip install onnxruntime", file=sys.stderr)
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def repo_root() -> Path:
    return ROOT


def model_paths() -> dict[str, Path]:
    root = repo_root()
    share = root / "deploy" / "onnx-e2e"
    return {
        "contentvec": share / "vec-768-layer-12.onnx",
        "rmvpe": share / "rmvpe.onnx",
        "generator": root / "output_model" / "onnx" / "linxi" / "linxi.onnx",
    }


def io_record(path: Path, model_key: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = [
        {"name": i.name, "shape": list(i.shape), "dtype": i.type}
        for i in sess.get_inputs()
    ]
    outputs = [
        {"name": o.name, "shape": list(o.shape), "dtype": o.type}
        for o in sess.get_outputs()
    ]
    primary_in = inputs[0]["name"] if len(inputs) == 1 else None
    primary_out = outputs[0]["name"] if len(outputs) == 1 else None
    return {
        "model": model_key,
        "path": str(path.relative_to(repo_root())) if path.is_relative_to(repo_root()) else str(path),
        "input_name": primary_in,
        "output_name": primary_out,
        "inputs": inputs,
        "outputs": outputs,
    }


def main() -> int:
    paths = model_paths()
    mapping = {
        "contentvec": ("linxi_contentvec_io.json", paths["contentvec"]),
        "rmvpe": ("linxi_rmvpe_io.json", paths["rmvpe"]),
        "generator": ("linxi_generator_io.json", paths["generator"]),
    }
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for key, (filename, path) in mapping.items():
        if not path.is_file():
            print(f"skip {filename}: missing {path}", file=sys.stderr)
            continue
        record = io_record(path, key)
        out = FIXTURES / filename
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
