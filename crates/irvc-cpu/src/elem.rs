//! CPU elementwise and reduction kernels.

use irvc_backend::{BinaryOp, ReduceOp, UnaryOp};
use irvc_core::{Error, MultiIndex, Result, Tensor, broadcast_shape, broadcast_strides, strides};

use crate::math;
use crate::par::par_parts;

pub fn unary(op: UnaryOp, x: &Tensor) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let mut out = vec![0.0f32; xv.len()];
    par_parts(&mut out, |off, part| {
        crate::simd::unary_apply(op, &xv[off..off + part.len()], part);
    });
    Tensor::new_f32(x.shape.clone(), out)
}

#[inline]
fn apply(op: BinaryOp, x: f32, y: f32) -> f32 {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        BinaryOp::Pow => math::powf(x, y),
        BinaryOp::Mod => math::fmodf(x, y),
    }
}

fn is_suffix(shape: &[usize], out: &[usize]) -> bool {
    if shape.len() > out.len() {
        return false;
    }
    out[out.len() - shape.len()..] == *shape
}

pub fn binary(op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let av = a.as_f32()?;
    let bv = b.as_f32()?;
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let n: usize = out_shape.iter().product();
    let mut out = vec![0.0f32; n];
    if a.shape == b.shape {
        par_parts(&mut out, |off, part| {
            let len = part.len();
            crate::simd::binary_apply(op, &av[off..off + len], &bv[off..off + len], part);
        });
        return Tensor::new_f32(out_shape, out);
    }
    if a.shape == out_shape && (bv.len() == 1 || is_suffix(&b.shape, &out_shape)) {
        let bn = bv.len();
        par_parts(&mut out, |off, part| {
            for (i, o) in part.iter_mut().enumerate() {
                let idx = off + i;
                *o = apply(op, av[idx], bv[idx % bn]);
            }
        });
        return Tensor::new_f32(out_shape, out);
    }
    if b.shape == out_shape && (av.len() == 1 || is_suffix(&a.shape, &out_shape)) {
        let an = av.len();
        par_parts(&mut out, |off, part| {
            for (i, o) in part.iter_mut().enumerate() {
                let idx = off + i;
                *o = apply(op, av[idx % an], bv[idx]);
            }
        });
        return Tensor::new_f32(out_shape, out);
    }
    let sa = broadcast_strides(&a.shape, &out_shape)?;
    let sb = broadcast_strides(&b.shape, &out_shape)?;
    let mut idx = vec![0usize; out_shape.len()];
    let (mut oa, mut ob) = (0usize, 0usize);
    for o in out.iter_mut() {
        *o = apply(op, av[oa], bv[ob]);
        for d in (0..out_shape.len()).rev() {
            idx[d] += 1;
            oa += sa[d];
            ob += sb[d];
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
            oa -= sa[d] * out_shape[d];
            ob -= sb[d] * out_shape[d];
        }
    }
    Tensor::new_f32(out_shape, out)
}

pub fn reduce(op: ReduceOp, x: &Tensor, axes: &[usize], keepdims: bool) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let rank = x.rank();
    let mut is_red = vec![false; rank];
    for &a in axes {
        if a >= rank {
            return Err(Error::shape(format!("reduce axis {a} out of range {rank}")));
        }
        is_red[a] = true;
    }
    let mut kept_shape = Vec::new();
    let mut keep_shape = Vec::new();
    for (d, &red) in is_red.iter().enumerate() {
        if red {
            if keepdims {
                keep_shape.push(1);
            }
        } else {
            kept_shape.push(x.shape[d]);
            keep_shape.push(x.shape[d]);
        }
    }
    let ostrides = strides(&kept_shape);
    let out_numel: usize = kept_shape.iter().product();
    let out_shape = if keepdims { keep_shape } else { kept_shape };
    let mut dim_stride = vec![0usize; rank];
    let mut k = 0;
    for d in 0..rank {
        if !is_red[d] {
            dim_stride[d] = ostrides[k];
            k += 1;
        }
    }
    let mut sums = vec![0.0f32; out_numel];
    let mut idx = vec![0usize; rank];
    let mut out_off = 0usize;
    for &v in xv {
        sums[out_off] += v;
        for d in (0..rank).rev() {
            idx[d] += 1;
            out_off += dim_stride[d];
            if idx[d] < x.shape[d] {
                break;
            }
            idx[d] = 0;
            out_off -= dim_stride[d] * x.shape[d];
        }
    }
    if op == ReduceOp::Mean {
        let count = (xv.len() / out_numel.max(1)).max(1) as f32;
        for s in sums.iter_mut() {
            *s /= count;
        }
    }
    let _ = MultiIndex::new(&[]);
    Tensor::new_f32(out_shape, sums)
}
