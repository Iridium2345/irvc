//! Host data-movement ops: Slice / Concat / Gather / Split.

use irvc_core::{Error, Result, Tensor, TensorData, strides};

use super::plan::{ConcatPlan, concat_plan, gather_indices, gather_plan, slice_ranges};
use super::{index_offsets, norm_axis, remap};

pub fn slice(
    t: &Tensor,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<Tensor> {
    let sr = slice_ranges(&t.shape, starts, ends, axes, steps)?;
    let rank = t.rank();
    let in_strides = strides(&t.shape);
    let total: usize = sr.out_shape.iter().product();
    let mut map: Vec<usize> = Vec::with_capacity(total);
    let mut out_idx = vec![0usize; rank];
    for _ in 0..total {
        let mut off = 0usize;
        for d in 0..rank {
            off += sr.ranges[d][out_idx[d]] * in_strides[d];
        }
        map.push(off);
        for d in (0..rank).rev() {
            out_idx[d] += 1;
            if out_idx[d] < sr.out_shape[d] {
                break;
            }
            out_idx[d] = 0;
        }
    }
    remap(t, sr.out_shape, &map)
}

pub fn concat(inputs: &[&Tensor], axis: i64) -> Result<Tensor> {
    let shapes: Vec<&[usize]> = inputs.iter().map(|t| &t.shape[..]).collect();
    let plan = concat_plan(&shapes, axis)?;
    let total = plan.outer * plan.out_shape[plan.axis] * plan.inner;
    let data = concat_data(inputs, &plan, total)?;
    Ok(Tensor {
        shape: plan.out_shape,
        data,
    })
}

fn concat_data(inputs: &[&Tensor], plan: &ConcatPlan, total: usize) -> Result<TensorData> {
    let (outer, inner) = (plan.outer, plan.inner);
    let out_depth = plan.out_shape[plan.axis];
    macro_rules! do_concat {
        ($variant:ident, $zero:expr) => {{
            let mut out = vec![$zero; total];
            let mut offset = 0usize;
            for (ti, t) in inputs.iter().enumerate() {
                let TensorData::$variant(v) = &t.data else {
                    return Err(Error::shape("concat: dtype mismatch"));
                };
                let depth = plan.depths[ti];
                for o in 0..outer {
                    let s = o * depth * inner;
                    let d = (o * out_depth + offset) * inner;
                    out[d..d + depth * inner].copy_from_slice(&v[s..s + depth * inner]);
                }
                offset += depth;
            }
            TensorData::$variant(out)
        }};
    }
    Ok(match &inputs[0].data {
        TensorData::F32(_) => do_concat!(F32, 0.0f32),
        TensorData::I64(_) => do_concat!(I64, 0i64),
        TensorData::I32(_) => do_concat!(I32, 0i32),
        TensorData::Bool(_) => do_concat!(Bool, false),
        TensorData::U8(_) => do_concat!(U8, 0u8),
    })
}

pub fn gather(data: &Tensor, indices: &Tensor, axis: i64) -> Result<Tensor> {
    let idx = indices.to_i64_vec()?;
    let plan = gather_plan(&data.shape, &indices.shape, axis)?;
    let checked = gather_indices(&idx, plan.dim)?;
    let d_strides = strides(&data.shape);
    let pre_offsets = index_offsets(&data.shape[..plan.axis], &d_strides[..plan.axis]);
    let post_offsets = index_offsets(&data.shape[plan.axis + 1..], &d_strides[plan.axis + 1..]);
    let mut map = Vec::with_capacity(plan.outer * checked.len() * plan.inner);
    for &po in &pre_offsets {
        for &a in &checked {
            let base = po + a * d_strides[plan.axis];
            for &qo in &post_offsets {
                map.push(base + qo);
            }
        }
    }
    remap(data, plan.out_shape, &map)
}

fn take_range(t: &Tensor, ax: usize, start: i64, len: i64) -> Result<Tensor> {
    slice(t, &[start], &[start + len], &[ax as i64], &[1])
}

pub fn split(t: &Tensor, axis: i64, sizes: Option<&[usize]>, n_out: usize) -> Result<Vec<Tensor>> {
    let rank = t.rank();
    let ax = norm_axis(axis, rank)?;
    let dim = t.shape[ax];
    let sizes: Vec<usize> = match sizes {
        Some(s) => {
            let sum: usize = s.iter().sum();
            if sum != dim {
                return Err(Error::shape(format!("split: sizes sum {sum} != dim {dim}")));
            }
            s.to_vec()
        }
        None => {
            if n_out == 0 || !dim.is_multiple_of(n_out) {
                return Err(Error::shape(format!(
                    "split: cannot split dim {dim} into {n_out}"
                )));
            }
            vec![dim / n_out; n_out]
        }
    };
    let mut out = Vec::with_capacity(sizes.len());
    let mut start = 0i64;
    for &sz in &sizes {
        out.push(take_range(t, ax, start, sz as i64)?);
        start += sz as i64;
    }
    Ok(out)
}
