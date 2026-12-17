//! Windowed-sinc (Kaiser) resampler for offline and realtime sample-rate conversion.

use irvc_core::{Error, Result};

const HALF_WIDTH_BASE: usize = 32;
const KAISER_BETA: f64 = 10.0;
const CUTOFF_SCALE: f64 = 0.96;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half = x / 2.0;
    for k in 1..=25 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Number of output samples for `resample`.
pub fn output_len(n_in: usize, in_sr: u32, out_sr: u32) -> usize {
    ((n_in as f64) * (out_sr as f64) / (in_sr as f64)).round() as usize
}

/// Resample mono audio with a Kaiser-windowed sinc kernel.
pub fn resample(input: &[f32], in_sr: u32, out_sr: u32) -> Result<Vec<f32>> {
    if in_sr == 0 || out_sr == 0 {
        return Err(Error::params("resample: sample rate must be > 0"));
    }
    if in_sr == out_sr {
        return Ok(input.to_vec());
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let ratio = out_sr as f64 / in_sr as f64;
    let scale = if ratio < 1.0 { 1.0 / ratio } else { 1.0 };
    let half = ((HALF_WIDTH_BASE as f64) * scale).ceil() as usize;
    let fc = 0.5 * ratio.min(1.0) * CUTOFF_SCALE; // cycles per input sample
    let n_out = output_len(input.len(), in_sr, out_sr);
    let n_in = input.len();
    let norm = bessel_i0(KAISER_BETA);
    let mut window = vec![0.0f64; 2 * half + 1];
    for (k, w) in window.iter_mut().enumerate() {
        let x = (k as f64 - half as f64) / half as f64;
        let arg = (1.0 - x * x).max(0.0).sqrt();
        *w = bessel_i0(KAISER_BETA * arg) / norm;
    }
    let mut out = Vec::with_capacity(n_out);
    let mut weights = vec![0.0f64; 2 * half + 1];
    for n in 0..n_out {
        let t = n as f64 / ratio;
        let center = t.floor() as isize;
        let frac = t - center as f64;
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for (j, wj) in weights.iter_mut().enumerate() {
            let k = j as isize - half as isize;
            let idx = center + k;
            let w = window[j] * 2.0 * fc * sinc(2.0 * fc * (k as f64 - frac));
            *wj = w;
            let i = idx.clamp(0, n_in as isize - 1) as usize;
            sum += input[i] as f64 * w;
            wsum += w;
        }
        out.push((sum / wsum) as f32);
    }
    Ok(out)
}
