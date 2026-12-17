//! Audio buffer utilities: reflection padding, DC blocking, RMS helpers.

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

/// Zero-pad on the left and right (constant mode).
pub fn zero_pad(data: &[f32], pad_left: usize, pad_right: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(pad_left + data.len() + pad_right);
    out.resize(pad_left, 0.0);
    out.extend_from_slice(data);
    out.resize(pad_left + data.len() + pad_right, 0.0);
    out
}

/// First-order DC blocker used by the pipeline front-end (high-pass 48 Hz).
pub fn dc_block(audio: &[f32], sample_rate: u32) -> Vec<f32> {
    let r = (-2.0f64 * std::f64::consts::PI * 48.0 / sample_rate as f64).exp();
    let mut out = Vec::with_capacity(audio.len());
    let mut x1 = 0.0f64;
    let mut y1 = 0.0f64;
    for &x in audio {
        let xf = x as f64;
        let y = xf - x1 + r * y1;
        out.push(y as f32);
        x1 = xf;
        y1 = y;
    }
    out
}

/// Root-mean-square amplitude of a slice.
pub fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    let sum: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum / x.len() as f64).sqrt() as f32
}
