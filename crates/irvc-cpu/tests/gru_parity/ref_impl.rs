//! Independent ONNX GRU reference implementation for CPU parity tests.

#[derive(Clone, Copy)]
pub(super) struct GruCfg {
    pub seq: usize,
    pub batch: usize,
    pub input: usize,
    pub h: usize,
    pub layout: usize,
    pub lbr: bool,
}

pub(super) struct GruWeights<'a> {
    pub w: &'a [f32],
    pub r: &'a [f32],
    pub b: &'a [f32],
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Row index of `(t, bi)` in the input layout.
pub(super) fn row_of(cfg: &GruCfg, t: usize, bi: usize) -> usize {
    if cfg.layout == 0 {
        t * cfg.batch + bi
    } else {
        bi * cfg.seq + t
    }
}

struct Gates {
    z: Vec<f32>,
    r: Vec<f32>,
    rh: Vec<f32>,
}

fn step_gates(cfg: &GruCfg, xrow: &[f32], state: &[f32], wts: &GruWeights<'_>) -> Gates {
    let h = cfg.h;
    let mut rh = vec![0.0f32; 3 * h];
    for (row, slot) in rh.iter_mut().enumerate() {
        let mut acc = wts.b[3 * h + row];
        for (&rk, &sk) in wts.r[row * h..(row + 1) * h].iter().zip(state.iter()) {
            acc += rk * sk;
        }
        *slot = acc;
    }
    let mut z = vec![0.0f32; h];
    let mut r = vec![0.0f32; h];
    for j in 0..h {
        let mut wacc = 0.0;
        for (&wk, &xk) in wts.w[j * cfg.input..(j + 1) * cfg.input]
            .iter()
            .zip(xrow.iter())
        {
            wacc += wk * xk;
        }
        z[j] = sigmoid(wacc + wts.b[j] + rh[j]);
        let mut racc = 0.0;
        for (&wk, &xk) in wts.w[(h + j) * cfg.input..(h + j + 1) * cfg.input]
            .iter()
            .zip(xrow.iter())
        {
            racc += wk * xk;
        }
        r[j] = sigmoid(racc + wts.b[h + j] + rh[h + j]);
    }
    Gates { z, r, rh }
}

fn step_state(cfg: &GruCfg, xrow: &[f32], state: &[f32], wts: &GruWeights<'_>) -> Vec<f32> {
    let gates = step_gates(cfg, xrow, state, wts);
    let h = cfg.h;
    let mut new_state = vec![0.0f32; h];
    for j in 0..h {
        let row = 2 * h + j;
        let mut hacc = 0.0;
        for (&wk, &xk) in wts.w[row * cfg.input..(row + 1) * cfg.input]
            .iter()
            .zip(xrow.iter())
        {
            hacc += wk * xk;
        }
        let hh = if cfg.lbr {
            (hacc + wts.b[row] + gates.r[j] * gates.rh[row]).tanh()
        } else {
            let mut rec = 0.0;
            for ((&rk, &gk), &sk) in wts.r[row * h..(row + 1) * h]
                .iter()
                .zip(gates.r.iter())
                .zip(state.iter())
            {
                rec += rk * gk * sk;
            }
            (hacc + wts.b[row] + wts.b[3 * h + row] + rec).tanh()
        };
        new_state[j] = (1.0 - gates.z[j]) * hh + gates.z[j] * state[j];
    }
    new_state
}

/// Naive ONNX GRU over one direction; gate order is (z, r, h).
pub(super) fn ref_direction(
    x: &[f32],
    cfg: &GruCfg,
    wts: &GruWeights<'_>,
    reverse: bool,
) -> Vec<f32> {
    let (h, seq, batch) = (cfg.h, cfg.seq, cfg.batch);
    let mut out = vec![0.0f32; seq * batch * h];
    for bi in 0..batch {
        let mut state = vec![0.0f32; h];
        for step in 0..seq {
            let t = if reverse { seq - 1 - step } else { step };
            let row = row_of(cfg, t, bi);
            let xrow = &x[row * cfg.input..(row + 1) * cfg.input];
            state = step_state(cfg, xrow, &state, wts);
            out[row * h..(row + 1) * h].copy_from_slice(&state);
        }
    }
    out
}

pub(super) fn ref_gru(
    cfg: &GruCfg,
    dir: &str,
    x: &[f32],
    wts: &GruWeights<'_>,
) -> (Vec<f32>, Vec<f32>) {
    let dirs = if dir == "bidirectional" { 2 } else { 1 };
    let h = cfg.h;
    let mut y = vec![0.0f32; cfg.seq * dirs * cfg.batch * h];
    let mut yh = vec![0.0f32; dirs * cfg.batch * h];
    for d in 0..dirs {
        let reverse = dir == "reverse" || (dir == "bidirectional" && d == 1);
        let wd = &wts.w[d * 3 * h * cfg.input..(d + 1) * 3 * h * cfg.input];
        let rd = &wts.r[d * 3 * h * h..(d + 1) * 3 * h * h];
        let bd = &wts.b[d * 6 * h..(d + 1) * 6 * h];
        let dir_wts = GruWeights {
            w: wd,
            r: rd,
            b: bd,
        };
        let one = ref_direction(x, cfg, &dir_wts, reverse);
        for bi in 0..cfg.batch {
            for t in 0..cfg.seq {
                let row = row_of(cfg, t, bi);
                let src = row * h;
                let dst = if cfg.layout == 0 {
                    ((t * dirs + d) * cfg.batch + bi) * h
                } else {
                    (row * dirs + d) * h
                };
                y[dst..dst + h].copy_from_slice(&one[src..src + h]);
            }
            let last_t = if reverse { 0 } else { cfg.seq - 1 };
            let src = row_of(cfg, last_t, bi) * h;
            let dst = (d * cfg.batch + bi) * h;
            yh[dst..dst + h].copy_from_slice(&one[src..src + h]);
        }
    }
    (y, yh)
}
