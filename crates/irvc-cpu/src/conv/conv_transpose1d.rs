//! CPU conv_transpose1d kernel: output-phase decomposition over the micro-tile.
//!
//! Output position `l = l_in * stride + ki * dil - pad0` splits by
//! `r = l mod stride`; each phase is a plain stride-1 sum over the taps that
//! land on that phase. Taps are packed once into `wp[group][tap][co][ci]` and
//! the input is zero-padded once so phase offsets need no bounds tests.

use irvc_backend::ConvTransposeAttr;
use irvc_core::{Error, Result, Tensor};

use super::deconv1d::{pack_weights, pad_input};
use super::{bias_vec, deconv_out_len, deconv1d_attr};
use crate::kernels::tier;

use super::deconv_run::{Ctx, Dims, Geom, run_batch};

struct Deconv1dShape {
    n: usize,
    cin: usize,
    l_in: usize,
    cout_g: usize,
    k: usize,
    group: usize,
}

fn validate_1d(x: &Tensor, w: &Tensor, a: &ConvTransposeAttr) -> Result<Deconv1dShape> {
    let (n, cin, l_in) = (x.shape[0], x.shape[1], x.shape[2]);
    let (w_cin, cout_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
    let group = a.group.max(1);
    if w_cin != cin {
        return Err(Error::shape(format!(
            "deconv1d weight cin {w_cin} != {cin}"
        )));
    }
    if cin % group != 0 || cout_g == 0 {
        return Err(Error::shape(
            "deconv1d input channels not divisible by group",
        ));
    }
    Ok(Deconv1dShape {
        n,
        cin,
        l_in,
        cout_g,
        k,
        group,
    })
}

fn fill_empty(y: &mut [f32], bs: Option<&[f32]>, n: usize, cout: usize, l_out: usize) {
    for co in 0..cout {
        let v = bs.map(|s| s[co]).unwrap_or(0.0);
        for ni in 0..n {
            let off = (ni * cout + co) * l_out;
            y[off..off + l_out].fill(v);
        }
    }
}

pub(super) fn conv_transpose1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    a: &ConvTransposeAttr,
) -> Result<Tensor> {
    let s = validate_1d(x, w, a)?;
    let (n, cin, l_in) = (s.n, s.cin, s.l_in);
    let cout = s.cout_g * s.group;
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    let (stride, pad0, pad1, dil, out_pad) = deconv1d_attr(a)?;
    let l_out = deconv_out_len(l_in, (pad0, pad1, out_pad), s.k, stride, dil);
    let bs = bias_vec(b, cout)?;
    let mut y = vec![0.0f32; n * cout * l_out];
    if l_out == 0 || cout == 0 || s.k == 0 || l_in == 0 {
        fill_empty(&mut y, bs, n, cout, l_out);
        return Tensor::new_f32(vec![n, cout, l_out], y);
    }
    let cin_pg = cin / s.group;
    let geom = Geom::new(&Dims {
        cin_pg,
        l_in,
        l_out,
        k: s.k,
        stride,
        pad0,
        dil,
    });
    let wp = pack_weights(ws, cin_pg, s.cout_g, s.k, s.group);
    let ctx = Ctx {
        g: &geom,
        mr: tier().mr,
        nr: tier().nr,
        cout_g: s.cout_g,
    };
    for ni in 0..n {
        let xb = &xs[ni * cin * l_in..(ni + 1) * cin * l_in];
        let xpad = pad_input(xb, cin, l_in, &geom);
        let yb = &mut y[ni * cout * l_out..(ni + 1) * cout * l_out];
        run_batch(yb, &xpad, wp.as_slice(), bs, &ctx)?;
    }
    Tensor::new_f32(vec![n, cout, l_out], y)
}
