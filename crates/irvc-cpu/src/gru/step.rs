//! GRU time-step state and gate updates.

use crate::math;
use crate::simd;

/// Recurrent weights of one GRU direction: `r` is `[3h, h]` and `b` is `[6h]`
/// (input bias `[3h]` followed by recurrent bias `[3h]`).
pub(super) struct DirWeights<'a> {
    pub r: &'a [f32],
    pub b: &'a [f32],
    pub h: usize,
}

/// Running state of one `(direction, batch)` sequence.
pub(super) struct GruState {
    pub h: Vec<f32>,
    rh: Vec<f32>,
    zr: Vec<f32>,
    reset: Vec<f32>,
    cand: Vec<f32>,
}

impl GruState {
    pub(super) fn new(h: usize) -> Self {
        Self {
            h: vec![0.0; h],
            rh: vec![0.0; 3 * h],
            zr: vec![0.0; 2 * h],
            reset: vec![0.0; h],
            cand: vec![0.0; h],
        }
    }
}

/// `rh[0..rows] = R[0..rows] * h + b_R[0..rows]`.
fn recurrent_rh(st: &mut GruState, dw: &DirWeights<'_>, rows: usize) {
    let h = dw.h;
    simd::gemv(dw.r, rows, h, &st.h, &mut st.rh[..rows]);
    for (v, b) in st.rh[..rows].iter_mut().zip(&dw.b[3 * h..3 * h + rows]) {
        *v += *b;
    }
}

/// Update gate `z` and reset gate `r` from the projected input `x` and `rh`.
fn gates(x: &[f32], st: &mut GruState) {
    for ((slot, xv), rh) in st.zr.iter_mut().zip(x).zip(&st.rh) {
        *slot = math::sigmoidf(*xv + *rh);
    }
}

/// Candidate hidden state with `linear_before_reset`.
fn step_lbr(x: &[f32], st: &mut GruState, h: usize) {
    for j in 0..h {
        let z = st.zr[j];
        let hh = math::tanhf(x[2 * h + j] + st.zr[h + j] * st.rh[2 * h + j]);
        st.h[j] = (1.0 - z) * hh + z * st.h[j];
    }
}

/// Candidate hidden state without `linear_before_reset`: `R_h` multiplies
/// `r * h`, so its rows are only needed here.
fn step_reset(x: &[f32], st: &mut GruState, dw: &DirWeights<'_>) {
    let h = dw.h;
    for j in 0..h {
        st.reset[j] = st.zr[h + j] * st.h[j];
    }
    simd::gemv(&dw.r[2 * h * h..], h, h, &st.reset[..h], &mut st.cand[..h]);
    for j in 0..h {
        let z = st.zr[j];
        let hh = math::tanhf(x[2 * h + j] + dw.b[5 * h + j] + st.cand[j]);
        st.h[j] = (1.0 - z) * hh + z * st.h[j];
    }
}

/// Advance one sequence step: update `st.h` from input projection row `x`.
pub(super) fn gru_step(x: &[f32], st: &mut GruState, dw: &DirWeights<'_>, lbr: bool) {
    let rows = if lbr { 3 * dw.h } else { 2 * dw.h };
    recurrent_rh(st, dw, rows);
    gates(x, st);
    if lbr {
        step_lbr(x, st, dw.h);
    } else {
        step_reset(x, st, dw);
    }
}
