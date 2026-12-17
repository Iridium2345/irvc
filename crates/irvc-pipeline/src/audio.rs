//! Audio buffer utilities: reflection padding.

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
