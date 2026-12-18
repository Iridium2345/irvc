//! Audio buffer utilities: reflection padding and the 16 kHz DC-blocking high-pass.

use irvc_core::{Error, Result};

/// Reflection indices as used by `numpy.pad(mode="reflect")` (edge not repeated).
#[inline]
fn reflect_index(d: usize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = d % period;
    if m < n { m } else { period - m }
}

/// Reflect-pad `data` on the left and right (`pad_left`/`pad_right` samples).
pub fn reflect_pad(data: &[f32], pad_left: usize, pad_right: usize) -> Vec<f32> {
    let n = data.len();
    let mut out = Vec::with_capacity(pad_left + n + pad_right);
    for pos in 0..pad_left {
        let dist = pad_left - pos;
        out.push(data[reflect_index(dist, n)]);
    }
    out.extend_from_slice(data);
    for k in 0..pad_right {
        out.push(data[reflect_index(n + k, n)]);
    }
    out
}

/// Butterworth order-5 high-pass at 48 Hz for 16 kHz audio, as second-order
/// sections: `scipy.signal.butter(5, 48, btype="high", fs=16000, output="sos")`.
const SOS: [[f64; 6]; 3] = [
    [
        0.9699606451838447,
        -0.9699606451838447,
        0.0,
        1.0,
        -0.9813258904926881,
        0.0,
    ],
    [1.0, -2.0, 1.0, 1.0, -1.9696106864374547, 0.9699606452559844],
    [1.0, -2.0, 1.0, 1.0, -1.9880652422382208, 0.9884184800471566],
];

/// Steady-state initial state of each section for a unit step input
/// (`scipy.signal.sosfilt_zi`).
const ZI: [[f64; 2]; 3] = [[-0.9699606451838423, 0.0], [0.0, 0.0], [0.0, 0.0]];

/// Odd-extension length of `sosfiltfilt`: `3 * ntaps`, `ntaps = 2 * 3 + 1 - 1`.
const PAD: usize = 18;

/// Odd extension as used by `scipy.signal.sosfiltfilt` (`padtype="odd"`).
fn odd_extend(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut out = Vec::with_capacity(n + 2 * PAD);
    for i in (1..=PAD).rev() {
        out.push(2.0 * x[0] - x[i]);
    }
    out.extend_from_slice(x);
    for i in 1..=PAD {
        out.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }
    out
}

/// One forward pass of the section cascade (direct form II transposed), with
/// every section initialised at `scale` times its unit-step steady state.
fn sos_pass(x: &[f64], scale: f64) -> Vec<f64> {
    let mut cur = x.to_vec();
    for (sec, [b0, b1, b2, _a0, a1, a2]) in SOS.iter().enumerate() {
        let mut z1 = ZI[sec][0] * scale;
        let mut z2 = ZI[sec][1] * scale;
        for v in cur.iter_mut() {
            let xi = *v;
            let y = b0 * xi + z1;
            z1 = b1 * xi - a1 * y + z2;
            z2 = b2 * xi - a2 * y;
            *v = y;
        }
    }
    cur
}

/// DC-blocking high-pass for 16 kHz audio, matching `scipy.signal.sosfiltfilt`
/// with the order-5 48 Hz Butterworth sections (forward-backward, odd
/// padding). Inputs of at most `PAD` samples are rejected, like scipy's
/// `padlen` check, instead of being returned unfiltered.
pub fn highpass_16k(x: &[f32]) -> Result<Vec<f32>> {
    if x.len() <= PAD {
        return Err(Error::params(format!(
            "highpass: input of {} samples is too short (needs more than {PAD})",
            x.len()
        )));
    }
    let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let ext = odd_extend(&xf);
    let y = sos_pass(&ext, ext[0]);
    let rev: Vec<f64> = y.iter().rev().copied().collect();
    let mut back = sos_pass(&rev, *y.last().unwrap_or(&0.0));
    back.reverse();
    Ok(back[PAD..back.len() - PAD]
        .iter()
        .map(|&v| v as f32)
        .collect())
}
