//! Independent parity tests for the CPU 2-D convolution kernel.
//!
//! The reference is a direct scalar evaluation written from the convolution
//! definition; it shares no code with the kernel under test.

mod common;

use common::{assert_close, lcg};
use irvc_backend::{ConvAttr, Epilogue};
use irvc_core::{Error, Tensor};
use irvc_cpu::conv::conv;

#[derive(Clone, Copy)]
struct Conv2dCfg {
    batch: usize,
    cin: usize,
    cout: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    strides: [usize; 2],
    pads: [usize; 4],
    dil: [usize; 2],
    group: usize,
}

fn out_dim(in_len: usize, pads: (usize, usize), k: usize, stride: usize, dil: usize) -> usize {
    (in_len + pads.0 + pads.1).saturating_sub(dil * (k - 1) + 1) / stride + 1
}

fn out_hw(c: &Conv2dCfg) -> (usize, usize) {
    (
        out_dim(c.h, (c.pads[0], c.pads[2]), c.kh, c.strides[0], c.dil[0]),
        out_dim(c.w, (c.pads[1], c.pads[3]), c.kw, c.strides[1], c.dil[1]),
    )
}

fn ref_conv2d(c: &Conv2dCfg, x: &[f32], w: &[f32], b: Option<&[f32]>) -> Vec<f32> {
    let (oh_n, ow_n) = out_hw(c);
    let (cin_g, co_pg) = (c.cin / c.group, c.cout / c.group);
    let mut y = vec![0.0f32; c.batch * c.cout * oh_n * ow_n];
    for ni in 0..c.batch {
        for co in 0..c.cout {
            let g = co / co_pg;
            for oh in 0..oh_n {
                for ow in 0..ow_n {
                    let mut acc = b.map(|s| s[co]).unwrap_or(0.0);
                    for ci in 0..cin_g {
                        for ki in 0..c.kh {
                            let ih =
                                (oh * c.strides[0] + ki * c.dil[0]) as isize - c.pads[0] as isize;
                            if ih < 0 || ih >= c.h as isize {
                                continue;
                            }
                            for kj in 0..c.kw {
                                let iw = (ow * c.strides[1] + kj * c.dil[1]) as isize
                                    - c.pads[1] as isize;
                                if iw < 0 || iw >= c.w as isize {
                                    continue;
                                }
                                let xi = ((ni * c.cin + g * cin_g + ci) * c.h + ih as usize) * c.w
                                    + iw as usize;
                                let wi = ((co * cin_g + ci) * c.kh + ki) * c.kw + kj;
                                acc += w[wi] * x[xi];
                            }
                        }
                    }
                    y[((ni * c.cout + co) * oh_n + oh) * ow_n + ow] = acc;
                }
            }
        }
    }
    y
}

fn check_conv2d(c: Conv2dCfg, with_bias: bool) {
    let (oh_n, ow_n) = out_hw(&c);
    let cin_g = c.cin / c.group;
    let mut seed = 0x2545_f491_u64
        ^ (c.cin as u64 * 7 + c.cout as u64 * 13 + c.kh as u64 * 3 + c.kw as u64 * 5);
    let x = lcg(&mut seed, c.batch * c.cin * c.h * c.w);
    let w = lcg(&mut seed, c.cout * cin_g * c.kh * c.kw);
    let b: Option<Vec<f32>> = with_bias.then(|| lcg(&mut seed, c.cout));
    let xt = Tensor::new_f32(vec![c.batch, c.cin, c.h, c.w], x.clone()).unwrap();
    let wt = Tensor::new_f32(vec![c.cout, cin_g, c.kh, c.kw], w.clone()).unwrap();
    let bt = b
        .as_ref()
        .map(|v| Tensor::new_f32(vec![c.cout], v.clone()).unwrap());
    let attr = ConvAttr {
        kernel_shape: vec![c.kh, c.kw],
        strides: c.strides.to_vec(),
        pads: c.pads.to_vec(),
        dilations: c.dil.to_vec(),
        group: c.group,
        epilogue: Epilogue::None,
    };
    let got = conv(&xt, &wt, bt.as_ref(), &attr).unwrap();
    assert_eq!(got.shape, vec![c.batch, c.cout, oh_n, ow_n]);
    let want = ref_conv2d(&c, &x, &w, b.as_deref());
    let what = format!(
        "conv2d cin={} cout={} k={}x{} s={:?} p={:?} d={:?} g={} in={}x{} batch={} bias={with_bias}",
        c.cin, c.cout, c.kh, c.kw, c.strides, c.pads, c.dil, c.group, c.h, c.w, c.batch
    );
    let got_vals = got.as_f32().unwrap();
    assert_close(&what, got_vals, &want);
    let again = conv(&xt, &wt, bt.as_ref(), &attr).unwrap();
    assert_eq!(
        got.as_f32().unwrap(),
        again.as_f32().unwrap(),
        "{what}: not deterministic"
    );
}

fn base() -> Conv2dCfg {
    Conv2dCfg {
        batch: 1,
        cin: 4,
        cout: 6,
        h: 5,
        w: 7,
        kh: 3,
        kw: 3,
        strides: [1, 1],
        pads: [1, 1, 1, 1],
        dil: [1, 1],
        group: 1,
    }
}

#[test]
fn conv2d_rmvpe_shapes() {
    let mut c = base();
    c.h = 4;
    c.w = 6;
    c.cin = 16;
    c.cout = 32;
    check_conv2d(c, true);
    let mut tiny = base();
    tiny.h = 2;
    tiny.w = 4;
    tiny.cin = 64;
    tiny.cout = 96;
    check_conv2d(tiny, true);
}

#[test]
fn conv2d_pointwise_and_channel_change() {
    let mut c = base();
    c.kh = 1;
    c.kw = 1;
    c.pads = [0, 0, 0, 0];
    c.cin = 7;
    c.cout = 5;
    check_conv2d(c, true);
    check_conv2d(c, false);
    c.cin = 16;
    c.cout = 3;
    check_conv2d(c, true);
}

#[test]
fn conv2d_strides_dilation_pads() {
    let mut c = base();
    c.strides = [2, 3];
    check_conv2d(c, true);
    let mut d = base();
    d.dil = [2, 1];
    check_conv2d(d, true);
    let mut p = base();
    p.pads = [1, 0, 2, 1];
    check_conv2d(p, true);
    check_conv2d(p, false);
}

#[test]
fn conv2d_groups_and_batch() {
    let mut c = base();
    c.cin = 4;
    c.cout = 6;
    c.group = 2;
    check_conv2d(c, true);
    let mut g = base();
    g.cin = 6;
    g.cout = 9;
    g.group = 3;
    g.batch = 2;
    g.pads = [1, 1, 1, 1];
    check_conv2d(g, true);
    let mut b = base();
    b.batch = 2;
    b.strides = [2, 2];
    b.pads = [1, 1, 1, 1];
    check_conv2d(b, true);
}

#[test]
fn conv2d_wide_panel_is_chunked() {
    let mut c = base();
    c.cin = 16;
    c.cout = 3;
    c.h = 64;
    c.w = 128;
    check_conv2d(c, true);
}

#[test]
fn conv2d_rejects_bad_params() {
    let x = Tensor::new_f32(vec![1, 3, 2, 2], vec![0.0; 12]).unwrap();
    let w = Tensor::new_f32(vec![2, 2, 1, 1], vec![0.0; 4]).unwrap();
    let attr = ConvAttr {
        kernel_shape: vec![1, 1],
        strides: vec![1, 1],
        pads: vec![0, 0, 0, 0],
        dilations: vec![1, 1],
        group: 2,
        epilogue: Epilogue::None,
    };
    let err = conv(&x, &w, None, &attr).unwrap_err();
    assert!(matches!(err, Error::Shape(_)), "group mismatch: {err:?}");
    let x2 = Tensor::new_f32(vec![1, 2, 2, 2], vec![0.0; 8]).unwrap();
    let w2 = Tensor::new_f32(vec![3, 2, 1, 1], vec![0.0; 6]).unwrap();
    let b = Tensor::new_f32(vec![2], vec![0.0; 2]).unwrap();
    let attr1 = ConvAttr {
        kernel_shape: vec![1, 1],
        strides: vec![1, 1],
        pads: vec![0, 0, 0, 0],
        dilations: vec![1, 1],
        group: 1,
        epilogue: Epilogue::None,
    };
    let err = conv(&x2, &w2, Some(&b), &attr1).unwrap_err();
    assert!(matches!(err, Error::Shape(_)), "bias length: {err:?}");
    let x3 = Tensor::new_f32(vec![2, 2], vec![0.0; 4]).unwrap();
    let err = conv(&x3, &w2, None, &attr1).unwrap_err();
    assert!(matches!(err, Error::Backend(_)), "rank: {err:?}");
}
