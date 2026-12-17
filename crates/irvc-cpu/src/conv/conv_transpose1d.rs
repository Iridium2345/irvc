//! CPU conv_transpose1d kernel: output-phase decomposition over the micro-tile.
//!
//! Output position `l = l_in * stride + ki * dil - pad0` splits by
//! `r = l mod stride`; each phase is a plain stride-1 sum over the taps that
//! land on that phase. Taps are packed once into `wp[group][tap][co][ci]` and
//! the input is zero-padded once so phase offsets need no bounds tests.

use irvc_backend::ConvTransposeAttr;
use irvc_core::{Error, Result, Tensor};

use super::{bias_vec, deconv_out_len, deconv1d_attr};
use crate::kernels::tier;
use crate::par::par_rows;

use super::deconv_run::{Ctx, Dims, Geom, run_batch};

pub(super) fn conv_transpose1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    a: &ConvTransposeAttr,
) -> Result<Tensor> {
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
    let cout = cout_g * group;
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    let (stride, pad0, pad1, dil, out_pad) = deconv1d_attr(a)?;
    let l_out = deconv_out_len(l_in, (pad0, pad1, out_pad), k, stride, dil);
    let bs = bias_vec(b, cout)?;
    let mut y = vec![0.0f32; n * cout * l_out];
    if l_out == 0 || cout == 0 || k == 0 || l_in == 0 {
        for co in 0..cout {
            let v = bs.map(|s| s[co]).unwrap_or(0.0);
            for ni in 0..n {
                let off = (ni * cout + co) * l_out;
                y[off..off + l_out].fill(v);
            }
        }
        return Tensor::new_f32(vec![n, cout, l_out], y);
    }
    let cin_pg = cin / group;
    let geom = Geom::new(&Dims {
        cin_pg,
        l_in,
        l_out,
        k,
        stride,
        pad0,
        dil,
    });
    let wp = pack_weights(ws, cin_pg, cout_g, k, group);
    let ctx = Ctx {
        g: &geom,
        mr: tier().mr,
        nr: tier().nr,
        cout_g,
    };
    for ni in 0..n {
        let xb = &xs[ni * cin * l_in..(ni + 1) * cin * l_in];
        let xpad = pad_input(xb, cin, l_in, &geom);
        let yb = &mut y[ni * cout * l_out..(ni + 1) * cout * l_out];
        run_batch(yb, &xpad, &wp, bs, &ctx)?;
    }
    Tensor::new_f32(vec![n, cout, l_out], y)
}

/// Pack `w[ci][co_g][ki]` into `wp[group][tap][co_g][ci]`.
fn pack_weights(w: &[f32], cin_pg: usize, cout_g: usize, k: usize, group: usize) -> Vec<f32> {
    let block = cout_g * cin_pg;
    let mut wp = vec![0.0f32; group * k * block];
    par_rows(&mut wp, block, |row, dst| {
        let g = row / k;
        let ki = row % k;
        for co in 0..cout_g {
            for ci in 0..cin_pg {
                let src = ((g * cin_pg + ci) * cout_g + co) * k + ki;
                dst[co * cin_pg + ci] = w[src];
            }
        }
    });
    wp
}

fn pad_input(x: &[f32], cin: usize, l_in: usize, g: &Geom) -> Vec<f32> {
    let mut xpad = vec![0.0f32; cin * g.l_pad];
    par_rows(&mut xpad, g.l_pad, |ci, row| {
        row[g.pad..g.pad + l_in].copy_from_slice(&x[ci * l_in..(ci + 1) * l_in]);
    });
    xpad
}
