#!/usr/bin/env python3
"""Export full-chain golden WAV + rnd.npy (deterministic) for Rust B1 tests."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E2E = ROOT / "deploy" / "onnx-e2e"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden"


def f0_repair(f0):
    """Mirror Rust `f0_repair::repair`: replace voiced jumps beyond 1.5x the
    voiced neighbourhood (+-2 frames, >=3 voiced) median."""
    f0 = np.asarray(f0, dtype=np.float32)
    out = f0.copy()
    n = len(f0)
    ratio = np.float32(1.5)
    for t in range(n):
        if f0[t] <= 0:
            continue
        lo = max(0, t - 2)
        hi = min(n, t + 3)
        nb = np.sort(f0[lo:hi][f0[lo:hi] > 0])
        if len(nb) < 3:
            continue
        med = nb[len(nb) // 2]
        if f0[t] > np.float32(med * ratio) or np.float32(f0[t] * ratio) < med:
            out[t] = med
    return out


def formant_smooth(hubert, strength):
    """Mirror Rust `formant::smooth_rows`: temporal EMA over the time axis of
    hubert [1, 768, T], y[t] = (1-s)*x[t] + s*y[t-1]."""
    s = float(strength)
    if s <= 0.0 or hubert.shape[2] < 2:
        return hubert
    s = np.float32(min(s, 1.0))
    k = np.float32(1.0) - s
    out = hubert.astype(np.float32, copy=True)
    for t in range(1, out.shape[2]):
        out[:, :, t] = k * out[:, :, t] + s * out[:, :, t - 1]
    return out


def main() -> int:
    try:
        sys.path.insert(0, str(E2E / ".venv" / "lib" / "python3.12" / "site-packages"))
        from tts_with_rvc.lib.infer_pack.onnx_inference import OnnxRVC, change_rms, get_f0_predictor
        import librosa
        from scipy import signal
    except ImportError as e:
        print(f"import failed: {e}", file=sys.stderr)
        return 1

    params_path = Path(__file__).resolve().parents[1] / "irvc-v2.toml"
    if not params_path.is_file():
        print(f"missing {params_path}", file=sys.stderr)
        return 1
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

    rnd_seed = int(params.get("rnd_seed", 42))
    np.random.seed(rnd_seed)

    orig_cwd = Path.cwd()
    try:
        import os

        os.chdir(E2E)
        sr = int(params["sample_rate"])
        rvc = OnnxRVC(str(onnx_path), sr=sr, device="cpu")
        index, big_npy = rvc.load_index(str(index_path))

        wav_orig, sr_orig = librosa.load(str(input_wav), sr=None, mono=True)
        if sr_orig != sr:
            wav_main_sr = librosa.resample(wav_orig, orig_sr=sr_orig, target_sr=sr, res_type="soxr_vhq")
        else:
            wav_main_sr = wav_orig

        original_length = len(wav_main_sr)
        wav_padded_main = np.pad(wav_main_sr, (rvc.t_pad_main_sr, rvc.t_pad_main_sr), mode="reflect")
        wav16k_orig = librosa.resample(wav_main_sr, orig_sr=sr, target_sr=16000, res_type="soxr_vhq")
        if highpass:
            wav16k_orig = np.ascontiguousarray(signal.sosfiltfilt(sos, wav16k_orig))
        wav16k_padded = np.pad(wav16k_orig, (rvc.t_pad_hubert_sr, rvc.t_pad_hubert_sr), mode="reflect")

        pitch_len = wav_padded_main.shape[0] // rvc.f0_hop_size
        f0_method = params.get("f0_method", "rmvpe")
        f0_pred = get_f0_predictor(
            f0_method, hop_length=rvc.f0_hop_size, sampling_rate=sr, device="cpu"
        )
        wav16k_pad = librosa.resample(
            wav_padded_main, orig_sr=sr, target_sr=16000, res_type="soxr_vhq"
        )
        if highpass:
            wav16k_pad = np.ascontiguousarray(signal.sosfiltfilt(sos, wav16k_pad))
        pitchf = f0_pred.compute_f0(wav=wav16k_pad, p_len=pitch_len, orig_sr=16000)

        filter_radius = int(params.get("filter_radius", 3))
        if filter_radius >= 3:
            f0_padded_filter = np.pad(
                pitchf, int((filter_radius - 1) / 2), mode="reflect"
            )
            pitchf = signal.medfilt(f0_padded_filter, filter_radius)[
                int((filter_radius - 1) / 2) : -int((filter_radius - 1) / 2)
            ]

        if bool(params.get("f0_repair", False)):
            pitchf = f0_repair(pitchf)

        pitch_shift = int(params.get("pitch", 0))
        pitchf = pitchf * (2 ** (pitch_shift / 12))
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
        hubert_raw = hubert.copy()
        hubert_length = hubert.shape[2]

        if hubert_length != len(pitch):
            target_len = hubert_length
            if len(pitch) < target_len:
                pitch = np.pad(
                    pitch,
                    (0, target_len - len(pitch)),
                    mode="constant",
                    constant_values=pitch[-1] if len(pitch) > 0 else 1,
                )
            else:
                pitch = pitch[:target_len]
            if len(pitchf) < target_len:
                x_old = np.linspace(0, 1, len(pitchf))
                x_new = np.linspace(0, 1, target_len)
                pitchf = np.interp(x_new, x_old, pitchf)
            else:
                pitchf = pitchf[:target_len]

        index_rate = float(params.get("index_rate", 0.75))
        if index is not None and index_rate > 0:
            hubert = rvc.apply_index(hubert, index, big_npy, index_rate)

        feats_blended = hubert.squeeze(0).transpose(1, 0).astype(np.float32)
        hubert = formant_smooth(hubert, params.get("formant_smooth", 0.0))

        protect = float(params.get("protect", 0.33))
        if protect < 0.5:
            m = np.where(pitchf > 0, 1.0, protect).astype(np.float32)[None, None, :]
            hubert = (hubert * m + hubert_raw * (1.0 - m)).astype(np.float32)

        pitch = pitch.reshape(1, hubert_length)
        pitchf_final = pitchf.reshape(1, hubert_length).astype(np.float32)
        ds = np.array([0]).astype(np.int64)
        rnd = np.random.randn(1, 192, hubert_length).astype(np.float32)
        hubert_length_np = np.array([hubert_length]).astype(np.int64)

        out_wav_padded = rvc.forward(
            hubert, hubert_length_np, pitch, pitchf_final, ds, rnd
        ).squeeze()

        trim_start = rvc.t_pad_main_sr
        trim_end = min(trim_start + original_length, len(out_wav_padded))
        out_wav = out_wav_padded[trim_start:trim_end]
        if len(out_wav) < original_length:
            out_wav = np.pad(out_wav, (0, original_length - len(out_wav)), mode="constant")
        elif len(out_wav) > original_length:
            out_wav = out_wav[:original_length]

        np.save(FIXTURES / "out_pre_rms.npy", out_wav.astype(np.float32))

        rms_mix_rate = float(params.get("rms_mix_rate", 0.25))
        if rms_mix_rate < 1.0:
            out_wav = change_rms(
                wav_main_sr, sr, out_wav.astype(np.float64), sr, rms_mix_rate
            ).astype(np.float32)

        audio_max = np.abs(out_wav).max() / 0.99
        if audio_max > 1:
            out_wav = out_wav / audio_max

        FIXTURES.mkdir(parents=True, exist_ok=True)
        np.save(FIXTURES / "rnd.npy", rnd)
        np.save(FIXTURES / "hubert_length.npy", np.array([hubert_length], dtype=np.int64))
        np.save(FIXTURES / "wav_40k.npy", wav_main_sr.astype(np.float32))
        np.save(FIXTURES / "wav_40k_padded.npy", wav_padded_main.astype(np.float32))
        np.save(FIXTURES / "wav_16k_padded.npy", wav16k_padded.astype(np.float32))
        np.save(FIXTURES / "feats.npy", feats_blended)
        np.save(FIXTURES / "pitch.npy", pitch.reshape(-1).astype(np.int64))
        np.save(FIXTURES / "pitchf.npy", pitchf_final.reshape(-1).astype(np.float32))

        import soundfile as sf

        out_path = FIXTURES / "linxi_onnx_test.wav"
        sf.write(str(out_path), out_wav, sr, subtype="FLOAT")
        print(f"wrote {out_path} (float32) and rnd.npy to {FIXTURES}")
    finally:
        os.chdir(orig_cwd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
