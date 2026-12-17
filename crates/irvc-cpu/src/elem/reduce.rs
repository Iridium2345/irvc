//! Reduction kernels: trailing-axis SIMD fast path and general fallback.

use irvc_backend::ReduceOp;
use irvc_core::{Result, Tensor, strides};

use crate::par::{PAR_MIN_ELEMS, par_rows};
use crate::simd;

pub(super) fn reduce_shape(
    shape: &[usize],
    is_red: &[bool],
    keepdims: bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut kept_shape = Vec::new();
    let mut keep_shape = Vec::new();
    for (d, &red) in is_red.iter().enumerate() {
        if red {
            if keepdims {
                keep_shape.push(1);
            }
        } else {
            kept_shape.push(shape[d]);
            keep_shape.push(shape[d]);
        }
    }
    (kept_shape, keep_shape)
}

/// Reduce over the trailing contiguous axes (`shape[first..]`).
pub(super) fn reduce_suffix(
    op: ReduceOp,
    xv: &[f32],
    shape: &[usize],
    first: usize,
    out_shape: Vec<usize>,
) -> Result<Tensor> {
    let rows: usize = shape[..first].iter().product();
    let row_len: usize = shape[first..].iter().product();
    let mut sums = vec![0.0f32; rows];
    if rows > 0 && row_len > 0 {
        if xv.len() >= PAR_MIN_ELEMS && rows >= 2 {
            par_rows(&mut sums, 1, |r, slot| {
                slot[0] = simd::sum(&xv[r * row_len..(r + 1) * row_len]);
            });
        } else {
            for (r, slot) in sums.iter_mut().enumerate() {
                *slot = simd::sum(&xv[r * row_len..(r + 1) * row_len]);
            }
        }
    }
    if op == ReduceOp::Mean {
        let denom = row_len.max(1) as f32;
        for s in sums.iter_mut() {
            *s /= denom;
        }
    }
    Tensor::new_f32(out_shape, sums)
}

/// Reduce over an arbitrary axis set with the general multi-index walk.
pub(super) fn reduce_general(
    op: ReduceOp,
    xv: &[f32],
    shape: &[usize],
    is_red: &[bool],
    out_numel: usize,
) -> Vec<f32> {
    let rank = shape.len();
    let kept_shape: Vec<usize> = (0..rank)
        .filter(|&d| !is_red[d])
        .map(|d| shape[d])
        .collect();
    let ostrides = strides(&kept_shape);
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
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
            out_off -= dim_stride[d] * shape[d];
        }
    }
    if op == ReduceOp::Mean {
        let count = (xv.len() / out_numel.max(1)).max(1) as f32;
        for s in sums.iter_mut() {
            *s /= count;
        }
    }
    sums
}
