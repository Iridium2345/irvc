//! Independent parity tests for the CPU GRU kernel.
//!
//! The reference evaluates the ONNX GRU recurrence directly with libm math;
//! it shares no code with the kernel under test.

mod common;

use common::{assert_close, lcg};
use irvc_backend::GruAttr;
use irvc_core::{Error, Tensor};
use irvc_cpu::gru::gru;

#[derive(Clone, Copy)]
struct GruCfg {
    seq: usize,
    batch: usize,
    input: usize,
    h: usize,
    layout: usize,
    lbr: bool,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Row index of `(t, bi)` in the input layout.
fn row_of(cfg: &GruCfg, t: usize, bi: usize) -> usize {
    if cfg.layout == 0 {
        t * cfg.batch + bi
    } else {
        bi * cfg.seq + t
    }
}

/// Naive ONNX GRU over one direction; gate order is (z, r, h).
fn ref_direction(
    x: &[f32],
    cfg: &GruCfg,
    w: &[f32],
    r: &[f32],
    b: &[f32],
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
            let mut rh = vec![0.0f32; 3 * h];
            for row in 0..3 * h {
                let mut acc = b[3 * h + row];
                for k in 0..h {
                    acc += r[row * h + k] * state[k];
                }
                rh[row] = acc;
            }
            let mut z = vec![0.0f32; h];
            let mut rr = vec![0.0f32; h];
            for j in 0..h {
                let mut wacc = 0.0;
                for k in 0..cfg.input {
                    wacc += w[j * cfg.input + k] * xrow[k];
                }
                z[j] = sigmoid(wacc + b[j] + rh[j]);
                let mut racc = 0.0;
                for k in 0..cfg.input {
                    racc += w[(h + j) * cfg.input + k] * xrow[k];
                }
                rr[j] = sigmoid(racc + b[h + j] + rh[h + j]);
            }
            let mut new_state = vec![0.0f32; h];
            for j in 0..h {
                let row = 2 * h + j;
                let mut hacc = 0.0;
                for k in 0..cfg.input {
                    hacc += w[row * cfg.input + k] * xrow[k];
                }
                let hh = if cfg.lbr {
                    (hacc + b[row] + rr[j] * rh[row]).tanh()
                } else {
                    let mut rec = 0.0;
                    for k in 0..h {
                        rec += r[row * h + k] * rr[k] * state[k];
                    }
                    (hacc + b[row] + b[3 * h + row] + rec).tanh()
                };
                new_state[j] = (1.0 - z[j]) * hh + z[j] * state[j];
            }
            state = new_state;
            out[row * h..(row + 1) * h].copy_from_slice(&state);
        }
    }
    out
}

fn ref_gru(
    cfg: &GruCfg,
    dir: &str,
    x: &[f32],
    w: &[f32],
    r: &[f32],
    b: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let dirs = if dir == "bidirectional" { 2 } else { 1 };
    let h = cfg.h;
    let mut y = vec![0.0f32; cfg.seq * dirs * cfg.batch * h];
    let mut yh = vec![0.0f32; dirs * cfg.batch * h];
    for d in 0..dirs {
        let reverse = dir == "reverse" || (dir == "bidirectional" && d == 1);
        let wd = &w[d * 3 * h * cfg.input..(d + 1) * 3 * h * cfg.input];
        let rd = &r[d * 3 * h * h..(d + 1) * 3 * h * h];
        let bd = &b[d * 6 * h..(d + 1) * 6 * h];
        let one = ref_direction(x, cfg, wd, rd, bd, reverse);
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

fn check_gru(cfg: GruCfg, dir: &str) {
    let dirs = if dir == "bidirectional" { 2 } else { 1 };
    let mut seed = 0x9e37_79b9_u64
        ^ (cfg.seq as u64 * 11 + cfg.batch as u64 * 5 + cfg.h as u64 * 7 + cfg.input as u64 * 3);
    let x = lcg(&mut seed, cfg.seq * cfg.batch * cfg.input);
    let w = lcg(&mut seed, dirs * 3 * cfg.h * cfg.input);
    let r = lcg(&mut seed, dirs * 3 * cfg.h * cfg.h);
    let b = lcg(&mut seed, dirs * 6 * cfg.h);
    let shape = if cfg.layout == 0 {
        vec![cfg.seq, cfg.batch, cfg.input]
    } else {
        vec![cfg.batch, cfg.seq, cfg.input]
    };
    let xt = Tensor::new_f32(shape, x.clone()).unwrap();
    let wt = Tensor::new_f32(vec![dirs, 3 * cfg.h, cfg.input], w.clone()).unwrap();
    let rt = Tensor::new_f32(vec![dirs, 3 * cfg.h, cfg.h], r.clone()).unwrap();
    let bt = Tensor::new_f32(vec![dirs, 6 * cfg.h], b.clone()).unwrap();
    let attr = GruAttr {
        hidden_size: cfg.h,
        direction: dir.to_string(),
        linear_before_reset: cfg.lbr,
        layout: cfg.layout,
    };
    let got = gru(&xt, &wt, &rt, &bt, &attr).unwrap();
    let (wy, wyh) = ref_gru(&cfg, dir, &x, &w, &r, &b);
    let what = format!(
        "gru dir={dir} seq={} batch={} in={} h={} layout={} lbr={}",
        cfg.seq, cfg.batch, cfg.input, cfg.h, cfg.layout, cfg.lbr
    );
    let want_y_shape = if cfg.layout == 0 {
        vec![cfg.seq, dirs, cfg.batch, cfg.h]
    } else {
        vec![cfg.batch, cfg.seq, dirs, cfg.h]
    };
    assert_eq!(got.y.shape, want_y_shape, "{what}: y shape");
    assert_eq!(
        got.y_h.shape,
        vec![dirs, cfg.batch, cfg.h],
        "{what}: y_h shape"
    );
    assert_close(&format!("{what} y"), got.y.as_f32().unwrap(), &wy);
    assert_close(&format!("{what} y_h"), got.y_h.as_f32().unwrap(), &wyh);
    let again = gru(&xt, &wt, &rt, &bt, &attr).unwrap();
    assert_eq!(
        got.y.as_f32().unwrap(),
        again.y.as_f32().unwrap(),
        "{what}: y not deterministic"
    );
}

#[test]
fn gru_rmvpe_bidirectional_shape() {
    let cfg = GruCfg {
        seq: 8,
        batch: 1,
        input: 12,
        h: 6,
        layout: 0,
        lbr: true,
    };
    check_gru(cfg, "bidirectional");
}

#[test]
fn gru_directions_layouts_and_lbr() {
    let mut fwd = GruCfg {
        seq: 5,
        batch: 2,
        input: 3,
        h: 4,
        layout: 0,
        lbr: true,
    };
    check_gru(fwd, "forward");
    fwd.lbr = false;
    check_gru(fwd, "forward");
    fwd.layout = 1;
    check_gru(fwd, "reverse");
    let mut bi = GruCfg {
        seq: 4,
        batch: 2,
        input: 3,
        h: 5,
        layout: 1,
        lbr: true,
    };
    check_gru(bi, "bidirectional");
    bi.layout = 0;
    bi.lbr = false;
    check_gru(bi, "bidirectional");
}

#[test]
fn gru_rejects_bad_params() {
    let x = Tensor::new_f32(vec![2, 1, 2], vec![0.0; 4]).unwrap();
    let w = Tensor::new_f32(vec![1, 6, 2], vec![0.0; 12]).unwrap();
    let r = Tensor::new_f32(vec![1, 6, 2], vec![0.0; 12]).unwrap();
    let b = Tensor::new_f32(vec![1, 12], vec![0.0; 12]).unwrap();
    let attr = |h: usize, dir: &str| GruAttr {
        hidden_size: h,
        direction: dir.to_string(),
        linear_before_reset: true,
        layout: 0,
    };
    let err = gru(&x, &w, &r, &b, &attr(2, "sideways"))
        .err()
        .expect("bad direction accepted");
    assert!(matches!(err, Error::Params(_)), "{err:?}");
    let err = gru(&x, &w, &r, &b, &attr(3, "forward"))
        .err()
        .expect("bad shape accepted");
    assert!(matches!(err, Error::Shape(_)), "{err:?}");
}
