//! Formant smoothing: temporal EMA over the generator phone feature rows.

/// Smooth `t_len` rows of `dim` features in place along the time axis:
/// `y[0] = x[0]`, `y[t] = (1 - strength) * x[t] + strength * y[t-1]`.
///
/// `strength <= 0`, `t_len < 2` or `dim == 0` leave `feats` unchanged.
pub fn smooth_rows(feats: &mut [f32], t_len: usize, dim: usize, strength: f32) {
    if strength <= 0.0 || t_len < 2 || dim == 0 {
        return;
    }
    let rows = t_len.min(feats.len() / dim);
    let s = strength.min(1.0);
    let k = 1.0 - s;
    for t in 1..rows {
        let (prev, cur) = feats.split_at_mut(t * dim);
        let prev = &prev[(t - 1) * dim..t * dim];
        for (d, v) in cur[..dim].iter_mut().enumerate() {
            *v = k * *v + s * prev[d];
        }
    }
}
