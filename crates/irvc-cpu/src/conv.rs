//! CPU kernels for Conv and ConvTranspose (1-D and 2-D).

use irvc_backend::{ConvAttr, ConvTransposeAttr};
use irvc_core::{Error, Result, Tensor};

use crate::par::par_rows;

/// Accumulate `y[l] += a * x[l * stride + offset]` for in-range positions.
#[inline]
fn acc_shifted(y: &mut [f32], x: &[f32], a: f32, offset: isize, stride: usize) {
    if stride == 1 {
        let lo = (-offset).max(0) as usize;
        if lo >= y.len() {
            return;
        }
        let hi_raw = x.len() as isize - offset;
        if hi_raw <= lo as isize {
            return;
        }
        let hi = (hi_raw as usize).min(y.len());
        if hi > lo {
            let xo = (lo as isize + offset) as usize;
            crate::simd::axpy(&mut y[lo..hi], &x[xo..xo + (hi - lo)], a);
        }
    } else {
        let stride = stride as isize;
        for (l, yv) in y.iter_mut().enumerate() {
            let xi = l as isize * stride + offset;
            if xi >= 0 && (xi as usize) < x.len() {
                *yv += a * x[xi as usize];
            }
        }
    }
}

fn bias_vec(b: Option<&Tensor>, cout: usize) -> Result<Option<&[f32]>> {
    match b {
        None => Ok(None),
        Some(t) => {
            let s = t.as_f32()?;
            if s.len() != cout {
                return Err(Error::shape(format!("conv bias len {} != {cout}", s.len())));
            }
            Ok(Some(s))
        }
    }
}

pub fn conv(x: &Tensor, w: &Tensor, b: Option<&Tensor>, a: &ConvAttr) -> Result<Tensor> {
    match x.rank() {
        3 => conv1d(x, w, b, a),
        4 => conv2d(x, w, b, a),
        r => Err(Error::backend(format!("conv supports rank 3/4, got {r}"))),
    }
}

fn out_len(in_len: usize, pad0: usize, pad1: usize, k: usize, stride: usize, dil: usize) -> usize {
    let eff = dil * (k - 1) + 1;
    (in_len + pad0 + pad1).saturating_sub(eff) / stride + 1
}

fn conv1d(x: &Tensor, w: &Tensor, b: Option<&Tensor>, a: &ConvAttr) -> Result<Tensor> {
    let (n, cin, l_in) = (x.shape[0], x.shape[1], x.shape[2]);
    let (cout, cin_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
    let group = a.group.max(1);
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    if cin != cin_g * group || cout % group != 0 {
        return Err(Error::shape(format!(
            "conv1d channel mismatch: cin={cin} w={} group={group} cout={cout}",
            w.shape[1]
        )));
    }
    let (stride, pad0, pad1, dil) = (a.strides[0], a.pads[0], a.pads[1], a.dilations[0]);
    let l_out = out_len(l_in, pad0, pad1, k, stride, dil);
    let bs = bias_vec(b, cout)?;
    let co_pg = cout / group;
    let mut y = vec![0.0f32; n * cout * l_out];
    let tile = 256usize;
    par_rows(&mut y, l_out, |idx, y_row| {
        let ni = idx / cout;
        let co = idx % cout;
        let g = co / co_pg;
        let mut acc = vec![0.0f32; tile.min(l_out.max(1))];
        let tcap = acc.len();
        for ts in (0..l_out).step_by(tcap) {
            let tlen = (l_out - ts).min(tcap);
            let ac = &mut acc[..tlen];
            match bs {
                Some(bs) => ac.fill(bs[co]),
                None => ac.fill(0.0),
            }
            for ci in 0..cin_g {
                let x_row = &xs[(ni * cin + g * cin_g + ci) * l_in..][..l_in];
                let w_row = &ws[(co * cin_g + ci) * k..][..k];
                for (ki, &wv) in w_row.iter().enumerate() {
                    if wv == 0.0 {
                        continue;
                    }
                    let offset = (ki * dil) as isize - pad0 as isize;
                    if stride == 1 {
                        let xstart = ts as isize + offset;
                        let lo = xstart.max(0);
                        let hi = (xstart + tlen as isize).min(l_in as isize);
                        if hi > lo {
                            let ao = (lo - xstart) as usize;
                            let n = (hi - lo) as usize;
                            crate::simd::axpy(
                                &mut ac[ao..ao + n],
                                &x_row[lo as usize..lo as usize + n],
                                wv,
                            );
                        }
                    } else {
                        let s = stride as isize;
                        let base = ts as isize * s + offset;
                        let lo = ceil_div(-base, stride).max(0) as usize;
                        let hi =
                            ((l_in as isize - 1 - base) / s + 1).clamp(0, tlen as isize) as usize;
                        for (l, dst) in ac.iter_mut().enumerate().take(hi).skip(lo) {
                            let xi = (base + l as isize * s) as usize;
                            *dst += wv * x_row[xi];
                        }
                    }
                }
            }
            y_row[ts..ts + tlen].copy_from_slice(ac);
        }
    });
    Tensor::new_f32(vec![n, cout, l_out], y)
}

fn conv2d(x: &Tensor, w: &Tensor, b: Option<&Tensor>, a: &ConvAttr) -> Result<Tensor> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (cout, cin_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    let group = a.group.max(1);
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    if cin != cin_g * group || cout % group != 0 {
        return Err(Error::shape("conv2d channel/group mismatch"));
    }
    let (sh, sw) = (a.strides[0], a.strides[1]);
    let (pt, pl, pb, pr) = (a.pads[0], a.pads[1], a.pads[2], a.pads[3]);
    let (dh, dw) = (a.dilations[0], a.dilations[1]);
    let out_h = out_len(h, pt, pb, kh, sh, dh);
    let out_w = out_len(wd, pl, pr, kw, sw, dw);
    let bs = bias_vec(b, cout)?;
    let co_pg = cout / group;
    let mut y = vec![0.0f32; n * cout * out_h * out_w];
    par_rows(&mut y, out_h * out_w, |idx, y_mat| {
        let ni = idx / cout;
        let co = idx % cout;
        let g = co / co_pg;
        if let Some(bs) = bs {
            y_mat.fill(bs[co]);
        }
        for ci in 0..cin_g {
            let x_ch = &xs[(ni * cin + g * cin_g + ci) * h * wd..][..h * wd];
            for ki in 0..kh {
                for kj in 0..kw {
                    let wv = ws[((co * cin_g + ci) * kh + ki) * kw + kj];
                    let off_w = (kj * dw) as isize - pl as isize;
                    for oh in 0..out_h {
                        let ih = (oh * sh) as isize + (ki * dh) as isize - pt as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let x_row = &x_ch[ih as usize * wd..][..wd];
                        let y_row = &mut y_mat[oh * out_w..][..out_w];
                        acc_shifted(y_row, x_row, wv, off_w, sw);
                    }
                }
            }
        }
    });
    Tensor::new_f32(vec![n, cout, out_h, out_w], y)
}

pub fn conv_transpose(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    a: &ConvTransposeAttr,
) -> Result<Tensor> {
    match x.rank() {
        3 => conv_transpose1d(x, w, b, a),
        4 => conv_transpose2d(x, w, b, a),
        r => Err(Error::backend(format!(
            "conv_transpose supports rank 3/4, got {r}"
        ))),
    }
}

fn deconv_out_len(
    in_len: usize,
    pad0: usize,
    pad1: usize,
    k: usize,
    stride: usize,
    dil: usize,
    out_pad: usize,
) -> usize {
    (in_len - 1) * stride + dil * (k - 1) + 1 + out_pad - pad0 - pad1
}

fn conv_transpose1d(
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
    let cout = cout_g * group;
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    let (stride, pad0, pad1, dil) = (a.strides[0], a.pads[0], a.pads[1], a.dilations[0]);
    let out_pad = a.output_padding.first().copied().unwrap_or(0);
    let l_out = deconv_out_len(l_in, pad0, pad1, k, stride, dil, out_pad);
    let bs = bias_vec(b, cout)?;
    let cin_pg = cin / group;
    let mut y = vec![0.0f32; n * cout * l_out];
    let tile = 256usize;
    par_rows(&mut y, l_out, |idx, y_row| {
        let ni = idx / cout;
        let co = idx % cout;
        let g = co / cout_g;
        let co_g = co % cout_g;
        let mut acc = vec![0.0f32; tile.min(l_out.max(1))];
        let tcap = acc.len();
        for ts in (0..l_out).step_by(tcap) {
            let tlen = (l_out - ts).min(tcap);
            let ac = &mut acc[..tlen];
            match bs {
                Some(bs) => ac.fill(bs[co]),
                None => ac.fill(0.0),
            }
            if l_in == 0 {
                y_row[ts..ts + tlen].copy_from_slice(ac);
                continue;
            }
            let kspan = ((k.saturating_sub(1)) * dil) as isize;
            let l_lo = ceil_div(ts as isize + pad0 as isize - kspan, stride).max(0);
            let l_hi = ((ts + tlen - 1 + pad0) / stride).min(l_in - 1);
            if l_hi < l_lo as usize {
                y_row[ts..ts + tlen].copy_from_slice(ac);
                continue;
            }
            for ci_l in 0..cin_pg {
                let ci = g * cin_pg + ci_l;
                let x_row = &xs[(ni * cin + ci) * l_in..][..l_in];
                let w_row = &ws[(ci * cout_g + co_g) * k..][..k];
                for l in l_lo..=l_hi as isize {
                    let xv = x_row[l as usize];
                    if xv == 0.0 {
                        continue;
                    }
                    let base = l * stride as isize - pad0 as isize;
                    if dil == 1 {
                        let ki_lo = (ts as isize - base).max(0);
                        let ki_hi = (ts as isize + tlen as isize - base).min(k as isize);
                        if ki_hi > ki_lo {
                            let ao = (base + ki_lo - ts as isize) as usize;
                            let kn = (ki_hi - ki_lo) as usize;
                            crate::simd::axpy(
                                &mut ac[ao..ao + kn],
                                &w_row[ki_lo as usize..ki_lo as usize + kn],
                                xv,
                            );
                        }
                    } else {
                        for (ki, &wv) in w_row.iter().enumerate() {
                            let p = base + (ki * dil) as isize;
                            if p >= ts as isize && p < (ts + tlen) as isize {
                                ac[(p - ts as isize) as usize] += wv * xv;
                            }
                        }
                    }
                }
            }
            y_row[ts..ts + tlen].copy_from_slice(ac);
        }
    });
    Tensor::new_f32(vec![n, cout, l_out], y)
}

fn ceil_div(a: isize, b: usize) -> isize {
    (a + b as isize - 1).div_euclid(b as isize)
}

fn conv_transpose2d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    a: &ConvTransposeAttr,
) -> Result<Tensor> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (_, cout_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    let group = a.group.max(1);
    let cout = cout_g * group;
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    let (sh, sw) = (a.strides[0], a.strides[1]);
    let (pt, pl, pb, pr) = (a.pads[0], a.pads[1], a.pads[2], a.pads[3]);
    let (dh, dw) = (a.dilations[0], a.dilations[1]);
    let op_h = a.output_padding.first().copied().unwrap_or(0);
    let op_w = a.output_padding.get(1).copied().unwrap_or(0);
    let out_h = deconv_out_len(h, pt, pb, kh, sh, dh, op_h);
    let out_w = deconv_out_len(wd, pl, pr, kw, sw, dw, op_w);
    let bs = bias_vec(b, cout)?;
    let cin_pg = cin / group;
    let mut y = vec![0.0f32; n * cout * out_h * out_w];
    par_rows(&mut y, out_h * out_w, |idx, y_mat| {
        let ni = idx / cout;
        let co = idx % cout;
        let g = co / cout_g;
        let co_g = co % cout_g;
        if let Some(bs) = bs {
            y_mat.fill(bs[co]);
        }
        for ci_l in 0..cin_pg {
            let ci = g * cin_pg + ci_l;
            let x_ch = &xs[(ni * cin + ci) * h * wd..][..h * wd];
            for ki in 0..kh {
                for kj in 0..kw {
                    let wv = ws[((ci * cout_g + co_g) * kh + ki) * kw + kj];
                    for ih in 0..h {
                        let oh = (ih * sh) as isize + (ki * dh) as isize - pt as isize;
                        if oh < 0 || oh >= out_h as isize {
                            continue;
                        }
                        for iw in 0..wd {
                            let ow = (iw * sw) as isize + (kj * dw) as isize - pl as isize;
                            if ow < 0 || ow >= out_w as isize {
                                continue;
                            }
                            y_mat[oh as usize * out_w + ow as usize] += wv * x_ch[ih * wd + iw];
                        }
                    }
                }
            }
        }
    });
    Tensor::new_f32(vec![n, cout, out_h, out_w], y)
}
