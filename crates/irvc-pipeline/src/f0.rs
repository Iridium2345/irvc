//! RMVPE salience decode, F0 post-processing and pitch quantization.

use std::collections::HashMap;
use std::sync::OnceLock;

use irvc_backend::Backend;
use irvc_core::{Error, Result, Tensor};
use irvc_graph::Graph;

/// Cents value of each of the 360 salience bins, built once per process.
fn cents_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..360)
            .map(|k| (20.0 * k as f64 + 1_997.379_408_437_619) as f32)
            .collect()
    })
}

/// Cents value of each of the 360 salience bins.
pub fn cents_mapping() -> Vec<f32> {
    cents_table().to_vec()
}

/// Decode salience [n_frames, 360] into F0 (Hz) with the reference thred=0.03.
pub fn decode_f0(salience: &[f32], n_frames: usize) -> Result<Vec<f32>> {
    if salience.len() != n_frames * 360 {
        return Err(Error::shape(format!(
            "salience len {}, expected {}",
            salience.len(),
            n_frames * 360
        )));
    }
    let cmap = cents_table();
    let mut out = Vec::with_capacity(n_frames);
    for t in 0..n_frames {
        let row = &salience[t * 360..(t + 1) * 360];
        let mut center = 0usize;
        let mut best = row[0];
        for (b, &v) in row.iter().enumerate() {
            if v > best {
                best = v;
                center = b;
            }
        }
        let mut prod = 0.0f32;
        let mut wsum = 0.0f32;
        for u in 0..9usize {
            // padded index p = center + u; salience index = p - 4
            let p = center as isize + u as isize;
            let (s, c) = if (4..364).contains(&p) {
                let idx = (p - 4) as usize;
                (row[idx], cmap[idx])
            } else {
                (0.0f32, 0.0f32)
            };
            prod += s * c;
            wsum += s;
        }
        let safe = if wsum < 1e-8 { 1e-8 } else { wsum };
        let mut cents = prod / safe;
        if best < 0.03 {
            cents = 0.0;
        }
        let f0 = if cents < 1e-5 {
            0.0
        } else {
            10.0 * 2.0f32.powf(cents / 1200.0)
        };
        out.push(f0);
    }
    Ok(out)
}

/// Linear interpolation from `old_len` uniform samples to `new_len` (np.interp over linspace).
pub fn interp_uniform(x: &[f32], new_len: usize) -> Vec<f32> {
    let old_len = x.len();
    if old_len == 0 || new_len == 0 {
        return Vec::new();
    }
    if old_len == new_len {
        return x.to_vec();
    }
    if old_len == 1 {
        return vec![x[0]; new_len];
    }
    let mut out = Vec::with_capacity(new_len);
    for k in 0..new_len {
        let p = if new_len == 1 {
            0.0
        } else {
            k as f64 * (old_len as f64 - 1.0) / (new_len as f64 - 1.0)
        };
        let i0 = p.floor() as usize;
        let i1 = (i0 + 1).min(old_len - 1);
        let frac = (p - i0 as f64) as f32;
        out.push(x[i0] * (1.0 - frac) + x[i1] * frac);
    }
    out
}

/// Median-of-3 with reflection padding, matching `np.pad(reflect,1)` + `medfilt(3)`.
pub fn median_filter3(x: &[f32]) -> Vec<f32> {
    median_filter(x, 3)
}

/// Odd-radius median filter matching reference `pad(reflect, (r-1)/2) + medfilt(r)[p:-p]`.
pub fn median_filter(x: &[f32], radius: usize) -> Vec<f32> {
    let n = x.len();
    if n == 0 || radius < 3 || radius.is_multiple_of(2) {
        return x.to_vec();
    }
    let p = radius / 2;
    let padded = crate::audio::reflect_pad(x, p, p);
    let mut out = Vec::with_capacity(n);
    let mut w = vec![0.0f32; radius];
    for k in 0..n {
        w.copy_from_slice(&padded[k..k + radius]);
        w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out.push(w[p]);
    }
    out
}

/// Applio `autotune_f0` lives in [`crate::autotune`]; re-exported here.
pub use crate::autotune::autotune_f0;

/// Applio `proposed_pitch` semitone offset: median of the unvoiced-interpolated
/// F0 compared with `threshold`, rounded and clamped to ±12.
pub fn proposed_pitch_up_key(f0: &[f32], threshold: f32) -> i32 {
    let valid: Vec<usize> = f0
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > 0.0)
        .map(|(i, _)| i)
        .collect();
    if valid.len() < 2 {
        return 0;
    }
    let mut vals = interp_over(f0, &valid);
    vals.sort_by(f32::total_cmp);
    let n = vals.len();
    let median = if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    };
    if median <= 0.0 || median.is_nan() {
        return 0;
    }
    let key = (12.0 * (threshold as f64 / median as f64).log2()).round_ties_even();
    key.clamp(-12.0, 12.0) as i32
}

/// Unvoiced rows linearly interpolated between voiced ones and clamped outside
/// them (what `proposed_pitch` takes its median over); empty when no row is
/// voiced.
pub(crate) fn filled_f0(f0: &[f32]) -> Vec<f32> {
    let valid: Vec<usize> = f0
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > 0.0)
        .map(|(i, _)| i)
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }
    interp_over(f0, &valid)
}

/// Linear interpolation over the voiced indices, clamping outside them
/// (`numpy.interp` over `valid_f0`).
fn interp_over(f0: &[f32], valid: &[usize]) -> Vec<f32> {
    let mut out = vec![f0[valid[0]]; f0.len()];
    for w in valid.windows(2) {
        let (a, b) = (w[0], w[1]);
        for (k, v) in out[a..b].iter_mut().enumerate() {
            let t = k as f32 / (b - a) as f32;
            *v = f0[a] + (f0[b] - f0[a]) * t;
        }
    }
    let last = *valid.last().unwrap_or(&0);
    for v in out.iter_mut().skip(last) {
        *v = f0[last];
    }
    out
}

/// Apply semitone shift and quantize F0 into pitch bins [1, 255].
pub fn quantize_pitch(pitchf: &[f32], pitch_shift: i32) -> Vec<i64> {
    let mult = (2.0f64).powf(pitch_shift as f64 / 12.0) as f32;
    let f0_mel_min = 1127.0f64 * (1.0f64 + 50.0f64 / 700.0).ln();
    let f0_mel_max = 1127.0f64 * (1.0f64 + 1100.0f64 / 700.0).ln();
    pitchf
        .iter()
        .map(|&f| {
            let f = f * mult;
            let mut m = 1127.0f64 * (1.0f64 + f as f64 / 700.0).ln();
            if m > 0.0 {
                m = (m - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
            }
            m = m.clamp(1.0, 255.0);
            m.round_ties_even() as i64
        })
        .collect()
}

/// Pad mel [128, n_frames] to a multiple of 32 frames and run RMVPE.
pub fn run_rmvpe(
    graph: &Graph,
    backend: &dyn Backend,
    mel: &[f32],
    n_frames: usize,
) -> Result<Vec<f32>> {
    let n_pad = 32 * ((n_frames - 1) / 32 + 1);
    let t_pad = n_pad.max(n_frames);
    let mut padded = vec![0.0f32; 128 * t_pad];
    for m in 0..128 {
        for t in 0..n_frames {
            padded[m * t_pad + t] = mel[m * n_frames + t];
        }
    }
    let mut feeds = HashMap::new();
    feeds.insert(
        "input".to_string(),
        Tensor::new_f32(vec![1, 128, t_pad], padded)?,
    );
    let out = graph.run(&feeds, backend)?;
    let hidden = out
        .get("output")
        .ok_or_else(|| Error::inference("rmvpe output `output` missing"))?;
    let hv = hidden.as_f32()?;
    if hidden.shape.len() != 3 || hidden.shape[2] != 360 || hidden.shape[1] < n_frames {
        return Err(Error::shape(format!(
            "unexpected rmvpe output shape {:?}",
            hidden.shape
        )));
    }
    let mut sal = Vec::with_capacity(n_frames * 360);
    for t in 0..n_frames {
        sal.extend_from_slice(&hv[t * 360..(t + 1) * 360]);
    }
    decode_f0(&sal, n_frames)
}
