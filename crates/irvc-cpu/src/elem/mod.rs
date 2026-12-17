//! CPU elementwise and reduction kernels.

mod bcast;
mod reduce;

use irvc_backend::{BinaryOp, ReduceOp, UnaryOp};
use irvc_core::{Error, Result, Tensor};

use crate::par::par_parts;
use crate::simd;

pub fn unary(op: UnaryOp, x: &Tensor) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let mut out = vec![0.0f32; xv.len()];
    par_parts(&mut out, |off, part| {
        simd::unary_apply(op, &xv[off..off + part.len()], part);
    });
    Tensor::new_f32(x.shape.clone(), out)
}

pub fn binary(op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let av = a.as_f32()?;
    let bv = b.as_f32()?;
    let out_shape = irvc_core::broadcast_shape(&a.shape, &b.shape)?;
    let out = bcast::binary_broadcast(
        bcast::BinOperands { op, a: av, b: bv },
        &a.shape,
        &b.shape,
        &out_shape,
    )?;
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
    let (kept_shape, keep_shape) = reduce::reduce_shape(&x.shape, &is_red, keepdims);
    let out_shape = if keepdims { keep_shape } else { kept_shape };
    if !is_red.iter().any(|&r| r) {
        return Tensor::new_f32(out_shape, xv.to_vec());
    }
    let first_red = is_red.iter().position(|&r| r).unwrap_or(rank);
    if is_red[first_red..].iter().all(|&r| r) {
        return reduce::reduce_suffix(op, xv, &x.shape, first_red, out_shape);
    }
    let out_numel: usize = out_shape.iter().product();
    let sums = reduce::reduce_general(op, xv, &x.shape, &is_red, out_numel);
    Tensor::new_f32(out_shape, sums)
}
