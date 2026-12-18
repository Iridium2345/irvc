//! Shared helpers for the kernel parity test binaries.
//!
//! Both test binaries compile this module; helpers used by only one of them
//! would otherwise warn as dead code, so `dead_code` is allowed here.

#![allow(dead_code)]

pub mod elem;

use irvc_backend::{ConvAttr, ConvTransposeAttr, Epilogue};
use irvc_core::Tensor;
use irvc_cpu::conv::{conv, conv_transpose};

pub const TOL: f32 = 2e-4;

pub fn lcg(seed: &mut u64, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((*seed >> 33) as u32 as f32) / (u32::MAX as f32);
        out.push(unit * 2.0 - 1.0);
    }
    out
}

pub fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = TOL * (1.0 + w.abs());
        assert!(
            (g - w).abs() <= tol,
            "{what}[{i}]: got {g}, want {w}, tol {tol}"
        );
    }
}

#[derive(Clone, Copy)]
pub struct ConvCfg {
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub stride: usize,
    pub pad0: usize,
    pub pad1: usize,
    pub dil: usize,
    pub group: usize,
    pub l_in: usize,
    pub batch: usize,
    pub out_pad: usize,
}

pub fn conv_l_out(c: &ConvCfg) -> usize {
    let eff = c.dil * (c.k - 1) + 1;
    (c.l_in + c.pad0 + c.pad1).saturating_sub(eff) / c.stride + 1
}

pub fn deconv_l_out(c: &ConvCfg) -> usize {
    (c.l_in - 1) * c.stride + c.dil * (c.k - 1) + 1 + c.out_pad - c.pad0 - c.pad1
}

pub fn ref_conv1d(c: &ConvCfg, x: &[f32], w: &[f32], b: Option<&[f32]>) -> Vec<f32> {
    let l_out = conv_l_out(c);
    let cin_g = c.cin / c.group;
    let co_pg = c.cout / c.group;
    let mut y = vec![0.0f32; c.batch * c.cout * l_out];
    for ni in 0..c.batch {
        for co in 0..c.cout {
            let g = co / co_pg;
            for l in 0..l_out {
                let mut acc = b.map(|s| s[co]).unwrap_or(0.0);
                for ci in 0..cin_g {
                    for ki in 0..c.k {
                        let idx = (l * c.stride + ki * c.dil) as isize - c.pad0 as isize;
                        if idx < 0 || idx as usize >= c.l_in {
                            continue;
                        }
                        let xv = x[(ni * c.cin + g * cin_g + ci) * c.l_in + idx as usize];
                        let wv = w[((co * cin_g + ci) * c.k) + ki];
                        acc += wv * xv;
                    }
                }
                y[(ni * c.cout + co) * l_out + l] = acc;
            }
        }
    }
    y
}

pub fn ref_deconv1d(c: &ConvCfg, x: &[f32], w: &[f32], b: Option<&[f32]>) -> Vec<f32> {
    let cin_pg = c.cin / c.group;
    let cout_g = c.cout / c.group;
    let l_out = deconv_l_out(c);
    let mut y = vec![0.0f32; c.batch * c.cout * l_out];
    for co in 0..c.cout {
        let bv = b.map(|s| s[co]).unwrap_or(0.0);
        for ni in 0..c.batch {
            let row = (ni * c.cout + co) * l_out;
            y[row..row + l_out].fill(bv);
        }
    }
    for ni in 0..c.batch {
        for co in 0..c.cout {
            let g = co / cout_g;
            let co_g = co % cout_g;
            for li in 0..c.l_in {
                for ki in 0..c.k {
                    let l = (li * c.stride + ki * c.dil) as isize - c.pad0 as isize;
                    if l < 0 || l as usize >= l_out {
                        continue;
                    }
                    let mut acc = 0.0f32;
                    for ci in 0..cin_pg {
                        let xv = x[(ni * c.cin + g * cin_pg + ci) * c.l_in + li];
                        let wv = w[((g * cin_pg + ci) * cout_g + co_g) * c.k + ki];
                        acc += wv * xv;
                    }
                    y[(ni * c.cout + co) * l_out + l as usize] += acc;
                }
            }
        }
    }
    y
}

pub fn check_conv1d(c: ConvCfg, with_bias: bool) {
    let mut seed = 0x51ed_270b_u64
        ^ (c.cin as u64 * 7 + c.cout as u64 * 13 + c.k as u64 * 3 + c.stride as u64 * 29);
    let x = lcg(&mut seed, c.batch * c.cin * c.l_in);
    let w = lcg(&mut seed, c.cout * (c.cin / c.group) * c.k);
    let b: Option<Vec<f32>> = with_bias.then(|| lcg(&mut seed, c.cout));
    let xt = Tensor::new_f32(vec![c.batch, c.cin, c.l_in], x.clone()).unwrap();
    let wt = Tensor::new_f32(vec![c.cout, c.cin / c.group, c.k], w.clone()).unwrap();
    let bt = b
        .as_ref()
        .map(|v| Tensor::new_f32(vec![c.cout], v.clone()).unwrap());
    let attr = ConvAttr {
        kernel_shape: vec![c.k],
        strides: vec![c.stride],
        pads: vec![c.pad0, c.pad1],
        dilations: vec![c.dil],
        group: c.group,
        epilogue: Epilogue::None,
    };
    let got = conv(&xt, &wt, bt.as_ref(), &attr).unwrap();
    let want = ref_conv1d(&c, &x, &w, b.as_deref());
    assert_eq!(got.shape, vec![c.batch, c.cout, conv_l_out(&c)]);
    let what = format!(
        "conv1d k={} s={} p={} d={} g={} l={} batch={}",
        c.k, c.stride, c.pad0, c.dil, c.group, c.l_in, c.batch
    );
    assert_close(&what, got.as_f32().unwrap(), &want);
}

pub fn check_conv_transpose1d(c: ConvCfg, with_bias: bool) {
    let mut seed = 0x9e37_79b9_u64
        ^ (c.cin as u64 * 11 + c.cout as u64 * 5 + c.k as u64 * 7 + c.stride as u64 * 3);
    let x = lcg(&mut seed, c.batch * c.cin * c.l_in);
    let w = lcg(&mut seed, c.cin * (c.cout / c.group) * c.k);
    let b: Option<Vec<f32>> = with_bias.then(|| lcg(&mut seed, c.cout));
    let xt = Tensor::new_f32(vec![c.batch, c.cin, c.l_in], x.clone()).unwrap();
    let wt = Tensor::new_f32(vec![c.cin, c.cout / c.group, c.k], w.clone()).unwrap();
    let bt = b
        .as_ref()
        .map(|v| Tensor::new_f32(vec![c.cout], v.clone()).unwrap());
    let attr = ConvTransposeAttr {
        kernel_shape: vec![c.k],
        strides: vec![c.stride],
        pads: vec![c.pad0, c.pad1],
        dilations: vec![c.dil],
        group: c.group,
        output_padding: vec![c.out_pad],
    };
    let got = conv_transpose(&xt, &wt, bt.as_ref(), &attr).unwrap();
    let want = ref_deconv1d(&c, &x, &w, b.as_deref());
    assert_eq!(got.shape, vec![c.batch, c.cout, deconv_l_out(&c)]);
    let what = format!(
        "deconv1d k={} s={} p={} d={} g={} op={} batch={}",
        c.k, c.stride, c.pad0, c.dil, c.group, c.out_pad, c.batch
    );
    assert_close(&what, got.as_f32().unwrap(), &want);
}

/// Compact case constructor: `dims = [cin, cout, k]`,
/// `spatial = [stride, pad, dil]`, `tail = [l_in, batch]`.
pub fn cfg(dims: [usize; 3], spatial: [usize; 3], group: usize, tail: [usize; 2]) -> ConvCfg {
    ConvCfg {
        cin: dims[0],
        cout: dims[1],
        k: dims[2],
        stride: spatial[0],
        pad0: spatial[1],
        pad1: spatial[1],
        dil: spatial[2],
        group,
        l_in: tail[0],
        batch: tail[1],
        out_pad: 0,
    }
}
