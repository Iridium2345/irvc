//! Independent parity tests for the CPU GRU kernel.
//!
//! The reference evaluates the ONNX GRU recurrence directly with libm math;
//! it shares no code with the kernel under test.

#[path = "../common/mod.rs"]
mod common;
mod ref_impl;

use common::{assert_close, lcg};
use irvc_backend::GruAttr;
use irvc_core::{Error, Tensor};
use irvc_cpu::gru::gru;
use ref_impl::{GruCfg, GruWeights, ref_gru};

struct GruData {
    x: Vec<f32>,
    w: Vec<f32>,
    r: Vec<f32>,
    b: Vec<f32>,
}

fn make_data(cfg: &GruCfg, dir: &str) -> GruData {
    let dirs = if dir == "bidirectional" { 2 } else { 1 };
    let mut seed = 0x9e37_79b9_u64
        ^ (cfg.seq as u64 * 11 + cfg.batch as u64 * 5 + cfg.h as u64 * 7 + cfg.input as u64 * 3);
    GruData {
        x: lcg(&mut seed, cfg.seq * cfg.batch * cfg.input),
        w: lcg(&mut seed, dirs * 3 * cfg.h * cfg.input),
        r: lcg(&mut seed, dirs * 3 * cfg.h * cfg.h),
        b: lcg(&mut seed, dirs * 6 * cfg.h),
    }
}

fn check_gru(cfg: GruCfg, dir: &str) {
    let dirs = if dir == "bidirectional" { 2 } else { 1 };
    let data = make_data(&cfg, dir);
    let (x, w, r, b) = (data.x, data.w, data.r, data.b);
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
    let wts = GruWeights {
        w: &w,
        r: &r,
        b: &b,
    };
    let (wy, wyh) = ref_gru(&cfg, dir, &x, &wts);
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
