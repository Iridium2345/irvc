//! Host data-movement ops: Slice / Concat / Gather / Split.

use irvc_core::{Error, Result, Tensor, TensorData, strides};

use super::{index_offsets, norm_axis, remap};

pub fn slice(
    t: &Tensor,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<Tensor> {
    let rank = t.rank();
    if starts.len() != ends.len() {
        return Err(Error::shape("slice: starts/ends length mismatch"));
    }
    let axes: Vec<usize> = if axes.is_empty() {
        (0..starts.len() as i64)
            .map(|i| norm_axis(i, rank))
            .collect::<Result<Vec<_>>>()?
    } else {
        axes.iter()
            .map(|&a| norm_axis(a, rank))
            .collect::<Result<Vec<_>>>()?
    };
    if axes.len() != starts.len() {
        return Err(Error::shape("slice: axes length mismatch"));
    }
    let mut ranges: Vec<Vec<usize>> = (0..rank).map(|d| (0..t.shape[d]).collect()).collect();
    for i in 0..starts.len() {
        let ax = axes[i];
        let dim = t.shape[ax] as i64;
        let step = steps.get(i).copied().unwrap_or(1);
        if step == 0 {
            return Err(Error::shape("slice: step 0"));
        }
        if dim == 0 {
            ranges[ax].clear();
            continue;
        }
        let mut s = starts[i];
        let mut e = ends[i];
        if s < 0 {
            s += dim;
        }
        if e < 0 {
            e += dim;
        }
        let (s, e) = if step > 0 {
            (s.clamp(0, dim), e.clamp(0, dim))
        } else {
            (s.clamp(0, dim - 1), e.clamp(-1, dim - 1))
        };
        let mut r = Vec::new();
        let mut v = s;
        while if step > 0 { v < e } else { v > e } {
            r.push(v as usize);
            v += step;
        }
        ranges[ax] = r;
    }
    let out_shape: Vec<usize> = ranges.iter().map(|r| r.len()).collect();
    let in_strides = strides(&t.shape);
    let total: usize = out_shape.iter().product();
    let mut map: Vec<usize> = Vec::with_capacity(total);
    let mut out_idx = vec![0usize; rank];
    for _ in 0..total {
        let mut off = 0usize;
        for d in 0..rank {
            off += ranges[d][out_idx[d]] * in_strides[d];
        }
        map.push(off);
        for d in (0..rank).rev() {
            out_idx[d] += 1;
            if out_idx[d] < out_shape[d] {
                break;
            }
            out_idx[d] = 0;
        }
    }
    remap(t, out_shape, &map)
}

pub fn concat(inputs: &[&Tensor], axis: i64) -> Result<Tensor> {
    if inputs.is_empty() {
        return Err(Error::shape("concat: no inputs"));
    }
    let rank = inputs[0].rank();
    let ax = norm_axis(axis, rank)?;
    let mut out_shape = inputs[0].shape.clone();
    let mut depths = Vec::with_capacity(inputs.len());
    let mut out_depth = 0usize;
    let outer: usize = inputs[0].shape[..ax].iter().product();
    let inner: usize = inputs[0].shape[ax + 1..].iter().product();
    for t in inputs {
        if t.rank() != rank {
            return Err(Error::shape("concat: rank mismatch"));
        }
        for d in 0..rank {
            if d != ax && t.shape[d] != inputs[0].shape[d] {
                return Err(Error::shape(format!("concat: dim {d} mismatch")));
            }
        }
        depths.push(t.shape[ax]);
        out_depth += t.shape[ax];
    }
    out_shape[ax] = out_depth;
    let total = outer * out_depth * inner;
    let data = concat_data(inputs, &depths, (outer, out_depth, inner), total)?;
    Ok(Tensor {
        shape: out_shape,
        data,
    })
}

fn concat_data(
    inputs: &[&Tensor],
    depths: &[usize],
    (outer, out_depth, inner): (usize, usize, usize),
    total: usize,
) -> Result<TensorData> {
    macro_rules! do_concat {
        ($variant:ident, $zero:expr) => {{
            let mut out = vec![$zero; total];
            let mut offset = 0usize;
            for (ti, t) in inputs.iter().enumerate() {
                let TensorData::$variant(v) = &t.data else {
                    return Err(Error::shape("concat: dtype mismatch"));
                };
                let depth = depths[ti];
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
    let rank = data.rank();
    let ax = norm_axis(axis, rank)?;
    let idx = indices.to_i64_vec()?;
    let dim = data.shape[ax] as i64;
    let mut out_shape = data.shape[..ax].to_vec();
    out_shape.extend_from_slice(&indices.shape);
    out_shape.extend_from_slice(&data.shape[ax + 1..]);
    let d_strides = strides(&data.shape);
    let pre_offsets = index_offsets(&data.shape[..ax], &d_strides[..ax]);
    let post_offsets = index_offsets(&data.shape[ax + 1..], &d_strides[ax + 1..]);
    let mut map = Vec::with_capacity(pre_offsets.len() * idx.len() * post_offsets.len());
    for &po in &pre_offsets {
        for &ii in &idx {
            let mut a = ii;
            if a < 0 {
                a += dim;
            }
            if a < 0 || a >= dim {
                return Err(Error::shape(format!(
                    "gather: index {ii} out of range for dim {dim}"
                )));
            }
            let base = po + a as usize * d_strides[ax];
            for &qo in &post_offsets {
                map.push(base + qo);
            }
        }
    }
    remap(data, out_shape, &map)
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
