//! Spectral-gate noise reduction (`clean_audio`) over mono samples.
//!
//! STFT of 1024 samples with hop 256 and the shared Hann analysis/synthesis
//! window; each bin's noise floor is the median of its frame magnitudes and
//! bins at or below the floor are attenuated by `strength`. The STFT geometry
//! is fixed in samples, so the sample rate does not enter the filter (the
//! argument is kept for parity with the reference `reduce_noise(y, sr, ...)`).

use crate::audio::reflect_pad;
use crate::mel::{FFT_SIZE, N_BINS, hann_window, shared_fft};

const HOP: usize = 256;

/// Gate `x` with strength in `[0, 1]` (validated by the config layer); 0
/// returns `x` unchanged. Output length equals `x.len()`.
pub fn spectral_gate(x: &[f32], _sr: u32, strength: f32) -> Vec<f32> {
    if x.is_empty() || strength <= 0.0 {
        return x.to_vec();
    }
    let padded = reflect_pad(x, FFT_SIZE / 2, FFT_SIZE / 2);
    let n_frames = 1 + (padded.len() - FFT_SIZE) / HOP;
    let spec = analyse(&padded, n_frames);
    let floors = bin_floors(&spec, n_frames);
    synthesise(&spec, n_frames, &floors, 1.0 - strength, x.len())
}

/// Forward STFT of `n_frames` frames starting at `t * HOP`: frame spectra
/// stored as `[re (FFT_SIZE), im (FFT_SIZE)]` per frame.
fn analyse(padded: &[f32], n_frames: usize) -> Vec<f32> {
    let fft = shared_fft();
    let hann = hann_window();
    let mut spec = vec![0.0f32; n_frames * FFT_SIZE * 2];
    let mut frame = vec![0.0f32; FFT_SIZE];
    let mut re = vec![0.0f32; FFT_SIZE];
    let mut im = vec![0.0f32; FFT_SIZE];
    for t in 0..n_frames {
        let start = t * HOP;
        for i in 0..FFT_SIZE {
            frame[i] = padded[start + i] * hann[i];
        }
        fft.real_forward(&frame, &mut re, &mut im);
        let base = t * FFT_SIZE * 2;
        spec[base..base + FFT_SIZE].copy_from_slice(&re);
        spec[base + FFT_SIZE..base + 2 * FFT_SIZE].copy_from_slice(&im);
    }
    spec
}

/// Per-bin median of the frame magnitudes (mean of the two middle values for
/// an even frame count).
fn bin_floors(spec: &[f32], n_frames: usize) -> Vec<f32> {
    let mut floors = vec![0.0f32; N_BINS];
    let mut mags = vec![0.0f32; n_frames];
    for k in 0..N_BINS {
        for (t, m) in mags.iter_mut().enumerate() {
            let base = t * FFT_SIZE * 2;
            let (r, i) = (spec[base + k], spec[base + FFT_SIZE + k]);
            *m = (r * r + i * i).sqrt();
        }
        mags.sort_by(f32::total_cmp);
        let mid = n_frames / 2;
        floors[k] = if n_frames % 2 == 1 {
            mags[mid]
        } else {
            0.5 * (mags[mid - 1] + mags[mid])
        };
    }
    floors
}

/// Write the gated conjugate-symmetric spectrum of one frame into `re`/`im`:
/// bins at or below their floor are scaled by `keep`, the rest pass at gain 1.
fn apply_gate(re: &mut [f32], im: &mut [f32], src: &[f32], floors: &[f32], keep: f32) {
    for k in 0..N_BINS {
        let (r, i) = (src[k], src[FFT_SIZE + k]);
        let mag = (r * r + i * i).sqrt();
        let g = if mag <= floors[k] { keep } else { 1.0 };
        re[k] = r * g;
        im[k] = i * g;
        if k > 0 && k < FFT_SIZE / 2 {
            re[FFT_SIZE - k] = r * g;
            im[FFT_SIZE - k] = -i * g;
        }
    }
}

/// Inverse STFT with overlap-add of the Hann-windowed frames, normalised by
/// the summed squared window; every output sample in `0..len` lies where the
/// window sum is positive because both ends are reflect-padded by `FFT_SIZE/2`.
fn synthesise(spec: &[f32], n_frames: usize, floors: &[f32], keep: f32, len: usize) -> Vec<f32> {
    let fft = shared_fft();
    let hann = hann_window();
    let total = len + FFT_SIZE;
    let mut acc = vec![0.0f32; total];
    let mut norm = vec![0.0f32; total];
    let mut re = vec![0.0f32; FFT_SIZE];
    let mut im = vec![0.0f32; FFT_SIZE];
    for t in 0..n_frames {
        let base = t * FFT_SIZE * 2;
        apply_gate(
            &mut re,
            &mut im,
            &spec[base..base + 2 * FFT_SIZE],
            floors,
            keep,
        );
        fft.inverse(&mut re, &mut im);
        let start = t * HOP;
        for i in 0..FFT_SIZE {
            let w = hann[i];
            acc[start + i] += re[i] * w;
            norm[start + i] += w * w;
        }
    }
    let pad = FFT_SIZE / 2;
    (0..len).map(|i| acc[pad + i] / norm[pad + i]).collect()
}

/// Session noise-floor state for streaming `clean_audio`: the per-bin floor
/// carried across windows so the gate does not re-estimate from one window
/// alone.
#[derive(Default)]
pub struct DenoiseState {
    floors: Vec<f32>,
}

impl DenoiseState {
    /// Current per-bin noise floor (empty before the first gated window).
    pub fn floors(&self) -> &[f32] {
        &self.floors
    }
}

/// Weight of the new window's per-bin median floor in the carried estimate.
const FLOOR_ALPHA: f32 = 0.2;

/// Gate `x` using a session-carried noise floor: the window's per-bin median
/// magnitude is blended into `state` with weight `FLOOR_ALPHA` and the carried
/// floor gates the window. Output length equals `x.len()`.
pub fn spectral_gate_state(
    x: &[f32],
    _sr: u32,
    strength: f32,
    state: &mut DenoiseState,
) -> Vec<f32> {
    if x.is_empty() || strength <= 0.0 {
        return x.to_vec();
    }
    let padded = reflect_pad(x, FFT_SIZE / 2, FFT_SIZE / 2);
    let n_frames = 1 + (padded.len() - FFT_SIZE) / HOP;
    let spec = analyse(&padded, n_frames);
    let local = bin_floors(&spec, n_frames);
    if state.floors.len() != N_BINS {
        state.floors = local;
    } else {
        for (f, l) in state.floors.iter_mut().zip(&local) {
            *f = (1.0 - FLOOR_ALPHA) * *f + FLOOR_ALPHA * *l;
        }
    }
    let floors = state.floors.clone();
    synthesise(&spec, n_frames, &floors, 1.0 - strength, x.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize) -> Vec<f32> {
        let mut state = 0x1234_5678u32;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / 16_777_216.0 - 0.5
            })
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn zero_strength_is_exact_identity_and_empty_is_empty() {
        let x = noise(777);
        assert_eq!(spectral_gate(&x, 40000, 0.0), x);
        assert!(spectral_gate(&[], 40000, 0.8).is_empty());
    }

    #[test]
    fn output_length_matches_input_and_is_deterministic() {
        for n in [1usize, 100, 1024, 2049, 5000] {
            let x = noise(n);
            let a = spectral_gate(&x, 16000, 1.0);
            let b = spectral_gate(&x, 16000, 1.0);
            assert_eq!(a.len(), n);
            assert_eq!(a, b);
            assert!(a.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn noise_is_attenuated_with_strength() {
        let x = noise(8192);
        let in_rms = rms(&x);
        let half = rms(&spectral_gate(&x, 16000, 0.5));
        let full = rms(&spectral_gate(&x, 16000, 1.0));
        assert!(full < in_rms * 0.9, "full {full} vs input {in_rms}");
        assert!(half < in_rms * 0.96, "half {half} vs input {in_rms}");
        assert!(half > full * 1.04, "half {half} not above full {full}");
    }

    #[test]
    fn bursts_above_floor_pass_while_quiet_noise_is_gated() {
        let n = 4096;
        let mut x: Vec<f32> = noise(n).iter().map(|v| v * 0.002).collect();
        let (a, b) = (1024, 2048);
        for (i, v) in x.iter_mut().enumerate().take(b).skip(a) {
            *v += 0.8 * (i as f32 * std::f32::consts::TAU * 1000.0 / 16000.0).sin();
        }
        let out = spectral_gate(&x, 16000, 1.0);
        let in_peak = x[a + 200..b - 200]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        let out_peak = out[a + 200..b - 200]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            (out_peak - in_peak).abs() < 0.08 * in_peak,
            "burst {in_peak} became {out_peak}"
        );
        let q_in = rms(&x[3000..3900]);
        let q_out = rms(&out[3000..3900]);
        assert!(q_out < q_in * 0.85, "quiet noise {q_in} became {q_out}");
    }
}
