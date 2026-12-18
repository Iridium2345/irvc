//! STFT log-mel front-end for RMVPE (parity with torch.stft center=True).

use std::path::Path;
use std::sync::OnceLock;

use irvc_core::{Error, Result};

use crate::audio::reflect_pad;
use crate::npy;

pub const N_FFT: usize = 1024;
pub const HOP: usize = 160;
pub const N_MEL: usize = 128;
pub const FFT_SIZE: usize = 1024;
pub const N_BINS: usize = FFT_SIZE / 2 + 1;

/// Simple radix-2 complex FFT with precomputed twiddles.
pub struct Fft {
    n: usize,
    rev: Vec<usize>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Fft {
    pub fn new(n: usize) -> Result<Self> {
        if !n.is_power_of_two() {
            return Err(Error::params(format!("fft size {n} is not a power of two")));
        }
        let bits = n.trailing_zeros();
        let mut rev = Vec::with_capacity(n);
        for i in 0..n {
            rev.push((i as u32).reverse_bits().wrapping_shr(32 - bits) as usize);
        }
        let cos: Vec<f32> = (0..n / 2)
            .map(|k| (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos() as f32)
            .collect();
        let sin: Vec<f32> = (0..n / 2)
            .map(|k| (2.0 * std::f64::consts::PI * k as f64 / n as f64).sin() as f32)
            .collect();
        Ok(Self { n, rev, cos, sin })
    }

    /// Radix-2 butterfly passes over bit-reversed data; `sign` is -1 for the
    /// forward transform and +1 for the inverse.
    fn butterflies(&self, re: &mut [f32], im: &mut [f32], sign: f32) {
        let n = self.n;
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut base = 0usize;
            while base < n {
                for j in 0..half {
                    let k = j * step;
                    let wr = self.cos[k];
                    let wi = sign * self.sin[k];
                    let a = base + j;
                    let b = a + half;
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
                base += len;
            }
            len <<= 1;
        }
    }

    /// Forward FFT of a real signal of length `n`; returns the first `n/2+1` bins.
    pub fn real_forward(&self, input: &[f32], re: &mut [f32], im: &mut [f32]) {
        re.fill(0.0);
        im.fill(0.0);
        for (i, &v) in input.iter().enumerate() {
            re[self.rev[i]] = v;
        }
        self.butterflies(re, im, -1.0);
    }

    /// Transform length.
    pub fn size(&self) -> usize {
        self.n
    }

    /// Inverse FFT normalised by `1/n`: takes a full spectrum in `re`/`im`
    /// (length `n`, conjugate-symmetric for a real signal) and leaves the
    /// time-domain signal in `re`/`im`.
    pub fn inverse(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        for i in 0..n {
            let j = self.rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        self.butterflies(re, im, 1.0);
        let inv = 1.0 / n as f32;
        for v in re.iter_mut() {
            *v *= inv;
        }
        for v in im.iter_mut() {
            *v *= inv;
        }
    }
}

/// Load the HTK mel filterbank fixture (`mel_basis_htk.npy`, shape [128, 513]).
pub fn load_basis(path: &Path) -> Result<Vec<f32>> {
    let t = npy::load_npy(path)?;
    if t.shape != [N_MEL, N_BINS] {
        return Err(Error::shape(format!(
            "mel basis shape {:?}, expected [{N_MEL}, {N_BINS}]",
            t.shape
        )));
    }
    Ok(t.as_f32()?.to_vec())
}

/// Shared radix-2 FFT of size [`FFT_SIZE`]; the twiddle/bit-reversal tables are
/// built once per process. `FFT_SIZE` is a power of two, so construction
/// cannot fail.
pub(crate) fn shared_fft() -> &'static Fft {
    static FFT: OnceLock<Fft> = OnceLock::new();
    FFT.get_or_init(|| Fft::new(FFT_SIZE).expect("FFT_SIZE is a power of two"))
}

/// Hann window of length [`N_FFT`], built once per process.
pub(crate) fn hann_window() -> &'static [f32] {
    static HANN: OnceLock<Vec<f32>> = OnceLock::new();
    HANN.get_or_init(|| {
        (0..N_FFT)
            .map(|i| {
                (0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos())) as f32
            })
            .collect()
    })
}

/// Compute log-mel from 16 kHz audio; returns row-major [128, n_frames] and frame count.
pub fn log_mel(audio: &[f32], basis: &[f32]) -> Result<(Vec<f32>, usize)> {
    if basis.len() != N_MEL * N_BINS {
        return Err(Error::params(format!(
            "mel basis len {}, expected {}",
            basis.len(),
            N_MEL * N_BINS
        )));
    }
    let padded = reflect_pad(audio, N_FFT / 2, N_FFT / 2);
    if padded.len() < N_FFT {
        return Err(Error::params("audio too short for mel spectrogram"));
    }
    let n_frames = 1 + (padded.len() - N_FFT) / HOP;
    let hann = hann_window();
    let fft = shared_fft();
    let mut frame = vec![0.0f32; FFT_SIZE];
    let mut re = vec![0.0f32; FFT_SIZE];
    let mut im = vec![0.0f32; FFT_SIZE];
    let mut mag = vec![0.0f32; N_BINS];
    let mut out = vec![0.0f32; N_MEL * n_frames];
    for t in 0..n_frames {
        let start = t * HOP;
        for i in 0..N_FFT {
            frame[i] = padded[start + i] * hann[i];
        }
        fft.real_forward(&frame, &mut re, &mut im);
        for k in 0..N_BINS {
            mag[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
        }
        for m in 0..N_MEL {
            let row = &basis[m * N_BINS..(m + 1) * N_BINS];
            let mut sum = 0.0f32;
            for (k, &mk) in mag.iter().enumerate() {
                sum += row[k] * mk;
            }
            out[m * n_frames + t] = sum.max(1e-5).ln();
        }
    }
    Ok((out, n_frames))
}

#[cfg(test)]
mod tests {
    use super::shared_fft;

    #[test]
    fn inverse_round_trips_forward() {
        let fft = shared_fft();
        let n = fft.size();
        let input: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.37).sin() + 0.25 * ((i as f32) * 0.11).cos())
            .collect();
        let mut re = vec![0.0f32; n];
        let mut im = vec![0.0f32; n];
        fft.real_forward(&input, &mut re, &mut im);
        fft.inverse(&mut re, &mut im);
        let scale = input.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (i, (&want, &got)) in input.iter().zip(re.iter()).enumerate() {
            assert!(
                (want - got).abs() < 1e-4 * scale,
                "sample {i}: {want} vs {got}"
            );
            assert!(im[i].abs() < 1e-4 * scale, "imag {i}: {}", im[i]);
        }
    }
}
