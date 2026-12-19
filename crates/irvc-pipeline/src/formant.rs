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

/// Cross-window smoothing state: the smoothed rows of the previous window,
/// reused for the overlap region of the next hop.
#[derive(Default)]
pub struct EmaState {
    pub rows: usize,
    pub data: Vec<f32>,
}

/// Geometry of one streaming smoothing step.
#[derive(Debug, Clone, Copy)]
pub struct StreamGeo {
    pub t_len: usize,
    pub dim: usize,
    pub strength: f32,
    pub hop_rows: usize,
}

/// Streaming EMA over `geo.t_len` window rows that advance by `geo.hop_rows`
/// per hop: the overlap rows (`t_len - hop_rows`) reuse the previous window's
/// smoothed values and the remaining rows continue the EMA from there. With
/// identical input rows this reproduces [`smooth_rows`] over the concatenated
/// sequence.
pub fn smooth_rows_stream(feats: &mut [f32], geo: &StreamGeo, state: &mut EmaState) {
    let StreamGeo {
        t_len,
        dim,
        strength,
        hop_rows,
    } = *geo;
    if strength <= 0.0 || t_len < 2 || dim == 0 {
        return;
    }
    let s = strength.min(1.0);
    let k = 1.0 - s;
    let mut start = 1usize;
    if state.rows == t_len && t_len > hop_rows && hop_rows > 0 && state.data.len() == t_len * dim {
        let overlap = t_len - hop_rows;
        feats[..overlap * dim].copy_from_slice(&state.data[hop_rows * dim..]);
        start = overlap;
    }
    for t in start..t_len {
        let (head, tail) = feats.split_at_mut(t * dim);
        let prev_row = &head[(t - 1) * dim..t * dim];
        for (v, p) in tail[..dim].iter_mut().zip(prev_row) {
            *v = k * *v + s * *p;
        }
    }
    state.rows = t_len;
    state.data.clear();
    state.data.extend_from_slice(&feats[..t_len * dim]);
}
