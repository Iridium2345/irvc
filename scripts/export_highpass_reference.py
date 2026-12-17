#!/usr/bin/env python3
"""Export scipy filtfilt reference for Rust highpass parity tests."""

from pathlib import Path

import numpy as np
from scipy import signal

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "golden" / "highpass_filtfilt_16k.npy"

bh, ah = signal.butter(5, 48, btype="high", fs=16000)
n = 512
x = (np.sin(np.arange(n, dtype=np.float32) * 0.013) * 0.5).astype(np.float32)
sos = signal.butter(5, 48, btype="high", fs=16000, output="sos")
y = signal.sosfiltfilt(sos, x).astype(np.float32)
OUT.parent.mkdir(parents=True, exist_ok=True)
np.save(OUT, y)
print(f"wrote {OUT} len={len(y)}")
