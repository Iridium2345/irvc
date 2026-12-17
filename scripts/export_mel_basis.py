#!/usr/bin/env python3
"""Export librosa HTK mel filterbank for Rust RMVPE parity."""

from pathlib import Path

import librosa
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "golden" / "mel_basis_htk.npy"

def main() -> None:
    basis = librosa.filters.mel(
        sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True
    ).astype(np.float32)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT, basis)
    print(f"wrote {OUT} shape={basis.shape}")


if __name__ == "__main__":
    main()
