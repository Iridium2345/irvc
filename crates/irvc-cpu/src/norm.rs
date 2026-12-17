//! CPU kernels for LayerNorm, Softmax, InstanceNorm and AveragePool.

use irvc_backend::{LayerNormAttr, PoolAttr};
use irvc_core::{Error, Result, Tensor};

use crate::math;
use crate::par::par_rows;

pub fn layer_norm(
    x: &Tensor,
    scale: &Tensor,
    bias: &Tensor,
    attr: &LayerNormAttr,
) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let rank = x.rank();
    let axis = if attr.axis < 0 {
        let a = rank as i64 + attr.axis;
        if a < 0 {
            return Err(Error::shape(format!(
                "layer_norm axis {} out of range",
                attr.axis
            )));
        }
        a as usize
    } else {
        attr.axis as usize
    };
    if axis >= rank {
        return Err(Error::shape(format!(
            "layer_norm axis {axis} >= rank {rank}"
        )));
    }
    let tail: usize = x.shape[axis..].iter().product();
    let sv = scale.as_f32()?;
    let bv = bias.as_f32()?;
    if sv.len() != tail || bv.len() != tail {
        return Err(Error::shape(format!(
            "layer_norm scale/bias len {}/{} != tail {tail}",
            sv.len(),
            bv.len()
        )));
    }
    let mut out = vec![0.0f32; xv.len()];
    let inv_tail = 1.0 / tail as f32;
    par_rows(&mut out, tail, |ri, row| {
        let xrow = &xv[ri * tail..ri * tail + tail];
        let mean = xrow.iter().sum::<f32>() * inv_tail;
        let var = xrow.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() * inv_tail;
        let inv = 1.0 / (var + attr.eps).sqrt();
        for j in 0..tail {
            row[j] = (xrow[j] - mean) * inv * sv[j] + bv[j];
        }
    });
    Tensor::new_f32(x.shape.clone(), out)
}

pub fn softmax(x: &Tensor, axis: i64) -> Result<Tensor> {
    let rank = x.rank();
    let axis = if axis < 0 {
        let a = rank as i64 + axis;
        if a < 0 {
            return Err(Error::shape(format!("softmax axis {axis} out of range")));
        }
        a as usize
    } else {
        axis as usize
    };
    if axis >= rank {
        return Err(Error::shape(format!("softmax axis {axis} >= rank {rank}")));
    }
    let dim = x.shape[axis];
    let inner: usize = x.shape[axis + 1..].iter().product();
    let outer: usize = x.shape[..axis].iter().product();
    let xv = x.as_f32()?;
    let mut out = vec![0.0f32; xv.len()];
    par_rows(&mut out, dim * inner, |oi, block| {
        if oi >= outer {
            return;
        }
        let base = oi * dim * inner;
        for i in 0..inner {
            let mut mx = f32::NEG_INFINITY;
            for d in 0..dim {
                let v = xv[base + d * inner + i];
                if v > mx {
                    mx = v;
                }
            }
            let mut sum = 0.0f32;
            for d in 0..dim {
                let e = math::expf(xv[base + d * inner + i] - mx);
                block[d * inner + i] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for d in 0..dim {
                block[d * inner + i] *= inv;
            }
        }
    });
    Tensor::new_f32(x.shape.clone(), out)
}

pub fn instance_norm(x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
    if x.rank() < 2 {
        return Err(Error::shape("instance_norm requires rank >= 2"));
    }
    let c = x.shape[1];
    let sp: usize = x.shape[2..].iter().product();
    let sv = scale.as_f32()?;
    let bv = bias.as_f32()?;
    if sv.len() != c || bv.len() != c {
        return Err(Error::shape(format!(
            "instance_norm scale/bias len {}/{} != channels {c}",
            sv.len(),
            bv.len()
        )));
    }
    let xv = x.as_f32()?;
    let mut out = vec![0.0f32; xv.len()];
    let inv_sp = 1.0 / sp as f32;
    par_rows(&mut out, sp, |ci, row| {
        let ch = ci % c;
        let off = ci * sp;
        let xrow = &xv[off..off + sp];
        let mean = xrow.iter().sum::<f32>() * inv_sp;
        let var = xrow.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() * inv_sp;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..sp {
            row[j] = (xrow[j] - mean) * inv * sv[ch] + bv[ch];
        }
    });
    Tensor::new_f32(x.shape.clone(), out)
}

/// Pool window geometry of one `(batch, channel)` plane.
struct PoolGeom {
    h: usize,
    w: usize,
    out_w: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
}

/// Full-window `2x2` stride-2 plane: every tap is in bounds, so the divisor is
/// the constant 4 and the window walk collapses to four contiguous loads.
fn pool2x2(x: &[f32], y: &mut [f32], w: usize, out_w: usize) {
    for (oh, yrow) in y.chunks_mut(out_w).enumerate() {
        let a = &x[2 * oh * w..][..w];
        let b = &x[(2 * oh + 1) * w..][..w];
        for (ow, slot) in yrow.iter_mut().enumerate() {
            let i = 2 * ow;
            *slot = (a[i] + a[i + 1] + b[i] + b[i + 1]) * 0.25;
        }
    }
}

/// General plane: taps outside the input are skipped and excluded from the
/// divisor.
fn pool_general(g: &PoolGeom, x: &[f32], y: &mut [f32]) {
    for (oh, yrow) in y.chunks_mut(g.out_w).enumerate() {
        for (ow, slot) in yrow.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for ki in 0..g.kernel.0 {
                let ih = (oh * g.stride.0 + ki) as isize - g.pad.0 as isize;
                if ih < 0 || ih >= g.h as isize {
                    continue;
                }
                let xrow = &x[ih as usize * g.w..][..g.w];
                for kj in 0..g.kernel.1 {
                    let iw = (ow * g.stride.1 + kj) as isize - g.pad.1 as isize;
                    if iw < 0 || iw >= g.w as isize {
                        continue;
                    }
                    sum += xrow[iw as usize];
                    cnt += 1;
                }
            }
            *slot = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
        }
    }
}

pub fn average_pool(x: &Tensor, attr: &PoolAttr) -> Result<Tensor> {
    if x.rank() != 4 {
        return Err(Error::unsupported("AveragePool rank != 4"));
    }
    let attrs_ok = attr.kernel_shape.len() == 2 && attr.strides.len() == 2 && attr.pads.len() == 4;
    if !attrs_ok {
        return Err(Error::shape(
            "AveragePool expects a 2-D kernel, 2 strides and 4 pads",
        ));
    }
    let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (kh, kw) = (attr.kernel_shape[0], attr.kernel_shape[1]);
    let (sh, sw) = (attr.strides[0], attr.strides[1]);
    let (pt, pl, pb, pr) = (attr.pads[0], attr.pads[1], attr.pads[2], attr.pads[3]);
    if kh == 0 || kw == 0 || sh == 0 || sw == 0 {
        return Err(Error::shape("AveragePool kernel and stride must be >= 1"));
    }
    if h + pt + pb < kh || w + pl + pr < kw {
        return Err(Error::shape(format!(
            "AveragePool kernel {kh}x{kw} exceeds padded input {h}x{w}"
        )));
    }
    let out_h = (h + pt + pb - kh) / sh + 1;
    let out_w = (w + pl + pr - kw) / sw + 1;
    let xv = x.as_f32()?;
    let mut out = vec![0.0f32; n * c * out_h * out_w];
    let geom = PoolGeom {
        h,
        w,
        out_w,
        kernel: (kh, kw),
        stride: (sh, sw),
        pad: (pt, pl),
    };
    let full_windows = kh == 2 && kw == 2 && sh == 2 && sw == 2 && pt + pl + pb + pr == 0;
    par_rows(&mut out, out_h * out_w, |plane, y_mat| {
        let x_ch = &xv[plane * h * w..][..h * w];
        if full_windows {
            pool2x2(x_ch, y_mat, w, out_w);
        } else {
            pool_general(&geom, x_ch, y_mat);
        }
    });
    Tensor::new_f32(vec![n, c, out_h, out_w], out)
}
