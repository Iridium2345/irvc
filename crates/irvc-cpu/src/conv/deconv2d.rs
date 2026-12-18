//! CPU kernel for 2-D ConvTranspose over the shared dense product.
//!
//! Entry point and output layout; the phase decomposition and per-phase work
//! unit live in [`deconv2d_job`].

use irvc_backend::ConvTransposeAttr;
use irvc_core::{Error, Result, Tensor};

use super::deconv2d_job::{Geom, Job, phases};
use super::{bias_vec, deconv_out_len};

fn out_dims(h: usize, wd: usize, kh: usize, kw: usize, a: &ConvTransposeAttr) -> (usize, usize) {
    let (sh, sw) = (a.strides[0], a.strides[1]);
    let (pt, pl, pb, pr) = (a.pads[0], a.pads[1], a.pads[2], a.pads[3]);
    let (dh, dw) = (a.dilations[0], a.dilations[1]);
    let op_h = a.output_padding.first().copied().unwrap_or(0);
    let out_w = deconv_out_len(
        wd,
        (pl, pr, a.output_padding.get(1).copied().unwrap_or(0)),
        kw,
        sw,
        dw,
    );
    let out_h = deconv_out_len(h, (pt, pb, op_h), kh, sh, dh);
    (out_h, out_w)
}

fn fill_bias(y: &mut [f32], bs: Option<&[f32]>, n: usize, cout: usize, n_pos: usize) {
    let Some(bs) = bs else { return };
    for (co, &v) in bs.iter().enumerate() {
        for ni in 0..n {
            let off = (ni * cout + co) * n_pos;
            y[off..off + n_pos].fill(v);
        }
    }
}

fn check_attrs(a: &ConvTransposeAttr) -> Result<()> {
    let (sh, sw) = (a.strides[0], a.strides[1]);
    let (dh, dw) = (a.dilations[0], a.dilations[1]);
    if sh == 0 || sw == 0 || dh == 0 || dw == 0 {
        return Err(Error::shape(
            "conv_transpose2d stride and dilation must be >= 1",
        ));
    }
    Ok(())
}

pub(super) fn conv_transpose2d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    a: &ConvTransposeAttr,
) -> Result<Tensor> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (w_cin, cout_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    let group = a.group.max(1);
    let cout = cout_g * group;
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    if w_cin != cin || cin % group != 0 {
        return Err(Error::shape(format!(
            "deconv2d channel mismatch: cin={cin} w_cin={w_cin} group={group}"
        )));
    }
    check_attrs(a)?;
    let (out_h, out_w) = out_dims(h, wd, kh, kw, a);
    let bs = bias_vec(b, cout)?;
    let mut y = vec![0.0f32; n * cout * out_h * out_w];
    fill_bias(&mut y, bs, n, cout, out_h * out_w);
    let g = Geom {
        xs,
        ws,
        cin,
        cout,
        cout_g,
        cin_pg: cin / group,
        h,
        wd,
        out_h,
        out_w,
        kh,
        kw,
        sh: a.strides[0],
        sw: a.strides[1],
    };
    let phs = phases(&g, a);
    for ni in 0..n {
        for gi in 0..group {
            for ph in &phs {
                Job { g: &g, ni, gi, ph }.run(&mut y)?;
            }
        }
    }
    Tensor::new_f32(vec![n, cout, out_h, out_w], y)
}
