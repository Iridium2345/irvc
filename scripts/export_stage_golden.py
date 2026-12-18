#!/usr/bin/env python3
"""Export intermediate arrays from tts-with-rvc-onnx for Rust stage golden tests."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E2E = ROOT / "deploy" / "onnx-e2e"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden"


def main() -> int:
    try:
        sys.path.insert(0, str(E2E / ".venv" / "lib" / "python3.12" / "site-packages"))
        from tts_with_rvc.lib.infer_pack.onnx_inference import OnnxRVC, get_f0_predictor
        import librosa
        from scipy import signal
    except ImportError as e:
        print(f"import failed: {e}", file=sys.stderr)
        return 1

    params_path = Path(__file__).resolve().parents[1] / "irvc-v2.toml"
    params = tomllib.loads(params_path.read_text(encoding="utf-8"))
    highpass = bool(params.get("highpass", True))
    sos = signal.butter(5, 48, btype="high", fs=16000, output="sos")
    input_wav = FIXTURES / "test_input.wav"
    if not input_wav.is_file():
        input_wav = E2E / "test_input.wav"
    onnx_path = ROOT / "output_model" / "onnx" / "linxi" / "linxi.onnx"
    index_path = ROOT / "output_model" / "onnx" / "linxi" / "linxi.index"
    if not onnx_path.is_file():
        print(f"missing {onnx_path}", file=sys.stderr)
        return 1

    orig_cwd = Path.cwd()
    try:
        import os

        os.chdir(E2E)
        rvc = OnnxRVC(str(onnx_path), sr=params["sample_rate"], device="cpu")
        index, big_npy = rvc.load_index(str(index_path))

        wav_orig, sr_orig = librosa.load(str(input_wav), sr=None, mono=True)
        sr = rvc.sampling_rate
        wav_main = (
            librosa.resample(wav_orig, orig_sr=sr_orig, target_sr=sr, res_type="soxr_vhq")
            if sr_orig != sr
            else wav_orig
        )
        t_pad = rvc.t_pad_main_sr
        wav_padded = np.pad(wav_main, (t_pad, t_pad), mode="reflect")
        wav16k = librosa.resample(wav_main, orig_sr=sr, target_sr=16000, res_type="soxr_vhq")
        if highpass:
            wav16k = np.ascontiguousarray(signal.sosfiltfilt(sos, wav16k))
        wav16k_padded = np.pad(wav16k, (rvc.t_pad_hubert_sr, rvc.t_pad_hubert_sr), mode="reflect")

        pitch_len = wav_padded.shape[0] // rvc.f0_hop_size
        f0_pred = get_f0_predictor("rmvpe", hop_length=rvc.f0_hop_size, sampling_rate=sr, device="cpu")
        wav16k_pad = librosa.resample(
            wav_padded, orig_sr=sr, target_sr=16000, res_type="soxr_vhq"
        )
        if highpass:
            wav16k_pad = np.ascontiguousarray(signal.sosfiltfilt(sos, wav16k_pad))
        pitchf = f0_pred.compute_f0(wav=wav16k_pad, p_len=pitch_len, orig_sr=16000)
        pitchf = pitchf * (2 ** (params.get("pitch", 0) / 12))
        f0_min, f0_max = 50, 1100
        f0_mel_min = 1127 * np.log(1 + f0_min / 700)
        f0_mel_max = 1127 * np.log(1 + f0_max / 700)
        f0_mel = 1127 * np.log(1 + pitchf / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        pitch = np.rint(f0_mel).astype(np.int64)

        hubert = rvc.vec_model(wav16k_padded)
        hubert = np.repeat(hubert, 2, axis=2)
        feats_raw = hubert.squeeze(0).transpose(1, 0).astype(np.float32)
        if index is not None and params.get("index_rate", 0) > 0:
            hubert = rvc.apply_index(hubert, index, big_npy, params["index_rate"])

        FIXTURES.mkdir(parents=True, exist_ok=True)
        np.save(FIXTURES / "feats_raw.npy", feats_raw)
        np.save(FIXTURES / "feats.npy", hubert.squeeze(0).transpose(1, 0).astype(np.float32))
        np.save(FIXTURES / "pitch.npy", pitch.astype(np.int64))
        np.save(FIXTURES / "pitchf.npy", pitchf.astype(np.float32))
        meta = {
            "hubert_length": int(hubert.shape[2]),
            "pitch_len": int(len(pitch)),
            "sample_rate": sr,
        }
        (FIXTURES / "stage_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"wrote golden arrays to {FIXTURES}")
    finally:
        os.chdir(orig_cwd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
