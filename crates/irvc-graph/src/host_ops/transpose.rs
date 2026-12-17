//! Host `Transpose`: direct row-major copy without an index table.

use irvc_core::{Error, Result, Tensor, TensorData, strides};

use super::norm_axis;

fn check_perm(perm: Option<&[i64]>, rank: usize) -> Result<Vec<usize>> {
    let perm: Vec<usize> = match perm {
        Some(p) => p
            .iter()
            .map(|&v| norm_axis(v, rank))
            .collect::<Result<Vec<_>>>()?,
        None => (0..rank).rev().collect(),
    };
    if perm.len() != rank {
        return Err(Error::shape(format!(
            "transpose: perm {perm:?} rank != {rank}"
        )));
    }
    let mut seen = vec![false; rank];
    for &p in &perm {
        if seen[p] {
            return Err(Error::shape(format!(
                "transpose: duplicated dim in perm {perm:?}"
            )));
        }
        seen[p] = true;
    }
    Ok(perm)
}

/// Copy `src` into `out_shape` reading with per-output-dim source strides
/// `pst`; the output is written sequentially and contiguous runs are copied
/// in one slice move.
fn transpose_typed<T: Copy>(src: &[T], out_shape: &[usize], pst: &[usize]) -> Vec<T> {
    let total: usize = out_shape.iter().product();
    let mut out = Vec::with_capacity(total);
    if total == 0 {
        return out;
    }
    let rank = out_shape.len();
    if rank == 0 {
        out.push(src[0]);
        return out;
    }
    let last_len = out_shape[rank - 1];
    let last_st = pst[rank - 1];
    let outer_dims = &out_shape[..rank - 1];
    let outer_count: usize = outer_dims.iter().product();
    if last_len == 0 || outer_count == 0 {
        return out;
    }
    let mut idx = vec![0usize; outer_dims.len()];
    let mut base = 0usize;
    for _ in 0..outer_count {
        if last_st == 1 {
            out.extend_from_slice(&src[base..base + last_len]);
        } else {
            let mut p = base;
            for _ in 0..last_len {
                out.push(src[p]);
                p += last_st;
            }
        }
        for d in (0..outer_dims.len()).rev() {
            idx[d] += 1;
            base += pst[d];
            if idx[d] < outer_dims[d] {
                break;
            }
            idx[d] = 0;
            base -= pst[d] * outer_dims[d];
        }
    }
    out
}

pub fn transpose(t: &Tensor, perm: Option<&[i64]>) -> Result<Tensor> {
    let rank = t.rank();
    let perm = check_perm(perm, rank)?;
    let out_shape: Vec<usize> = perm.iter().map(|&p| t.shape[p]).collect();
    let in_strides = strides(&t.shape);
    let pst: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();
    let data = match &t.data {
        TensorData::F32(v) => TensorData::F32(transpose_typed(v, &out_shape, &pst)),
        TensorData::I64(v) => TensorData::I64(transpose_typed(v, &out_shape, &pst)),
        TensorData::I32(v) => TensorData::I32(transpose_typed(v, &out_shape, &pst)),
        TensorData::Bool(v) => TensorData::Bool(transpose_typed(v, &out_shape, &pst)),
        TensorData::U8(v) => TensorData::U8(transpose_typed(v, &out_shape, &pst)),
    };
    Ok(Tensor {
        shape: out_shape,
        data,
    })
}
