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

pub fn average_pool(x: &Tensor, attr: &PoolAttr) -> Result<Tensor> {
    if x.rank() != 4 {
        return Err(Error::unsupported("AveragePool rank != 4"));
    }
    let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (kh, kw) = (attr.kernel_shape[0], attr.kernel_shape[1]);
    let (sh, sw) = (attr.strides[0], attr.strides[1]);
    let (pt, pl, pb, pr) = (attr.pads[0], attr.pads[1], attr.pads[2], attr.pads[3]);
    let out_h = (h + pt + pb - kh) / sh + 1;
    let out_w = (w + pl + pr - kw) / sw + 1;
    let xv = x.as_f32()?;
    let mut out = vec![0.0f32; n * c * out_h * out_w];
    par_rows(&mut out, out_h * out_w, |idx, y_mat| {
        let ni = idx / c;
        let ch = idx % c;
        let x_ch = &xv[(ni * c + ch) * h * w..][..h * w];
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut sum = 0.0f32;
                let mut cnt = 0usize;
                for ki in 0..kh {
                    let ih = (oh * sh) as isize + ki as isize - pt as isize;
                    if ih < 0 || ih >= h as isize {
                        continue;
                    }
                    for kj in 0..kw {
                        let iw = (ow * sw) as isize + kj as isize - pl as isize;
                        if iw < 0 || iw >= w as isize {
                            continue;
                        }
                        sum += x_ch[ih as usize * w + iw as usize];
                        cnt += 1;
                    }
                }
                y_mat[oh * out_w + ow] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
            }
        }
    });
    Tensor::new_f32(vec![n, c, out_h, out_w], out)
}
