//! Host (shape/metadata) tensor ops for graph execution.

mod expand;
mod index;
mod misc;
mod pad;
mod plan;
mod transpose;

pub use expand::expand;
pub use index::{concat, gather, slice, split};
pub use misc::{BatchNormParams, batch_norm, bn_affine, constant_of_shape};
pub use pad::pad;
pub(crate) use plan::{
    concat_plan, gather_indices, gather_plan, pad_shape, slice_ranges, transpose_perm,
};
pub use transpose::transpose;

use irvc_core::{Error, Result, Tensor, TensorData, flat_index};

/// Map `src` elements into a new shape through a flat element index table.
pub fn remap(src: &Tensor, shape: Vec<usize>, map: &[usize]) -> Result<Tensor> {
    let len: usize = shape.iter().product();
    if map.len() != len {
        return Err(Error::shape(format!(
            "remap: map len {} != output numel {len}",
            map.len()
        )));
    }
    let src_len = src.numel();
    if let Some(&bad) = map.iter().find(|&&i| i >= src_len) {
        return Err(Error::shape(format!(
            "remap: index {bad} out of range for source numel {src_len} (src shape {:?}, out shape {:?})",
            src.shape, shape
        )));
    }
    let data = match &src.data {
        TensorData::F32(v) => TensorData::F32(map.iter().map(|&i| v[i]).collect()),
        TensorData::I64(v) => TensorData::I64(map.iter().map(|&i| v[i]).collect()),
        TensorData::I32(v) => TensorData::I32(map.iter().map(|&i| v[i]).collect()),
        TensorData::Bool(v) => TensorData::Bool(map.iter().map(|&i| v[i]).collect()),
        TensorData::U8(v) => TensorData::U8(map.iter().map(|&i| v[i]).collect()),
    };
    Ok(Tensor { shape, data })
}

/// Flat offsets of every multi-index in `shape` with strides `st`.
pub(super) fn index_offsets(shape: &[usize], st: &[usize]) -> Vec<usize> {
    let total: usize = shape.iter().product();
    let mut out = Vec::with_capacity(total);
    if total == 0 {
        return out;
    }
    let mut idx = vec![0usize; shape.len()];
    for _ in 0..total {
        out.push(flat_index(&idx, st));
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

/// Normalize a negative axis against `rank` and bounds-check it.
pub fn norm_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(Error::shape(format!(
            "axis {axis} out of range for rank {rank}"
        )));
    }
    Ok(a as usize)
}

pub fn shape_of(t: &Tensor) -> Result<Tensor> {
    let dims: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
    let n = dims.len();
    Tensor::new_i64(vec![n], dims)
}

/// Output shape of `reshape`; shared by host and device-resident execution.
pub fn reshape_shape(shape: &[usize], shape_in: &[i64], allowzero: bool) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::with_capacity(shape_in.len());
    let mut infer_at: Option<usize> = None;
    for (i, &d) in shape_in.iter().enumerate() {
        if d == -1 {
            if infer_at.is_some() {
                return Err(Error::shape("reshape: multiple -1 dimensions"));
            }
            infer_at = Some(i);
            out.push(1);
        } else if d == 0 && !allowzero {
            let src = *shape.get(i).ok_or_else(|| {
                Error::shape(format!("reshape: zero dim at axis {i} out of range"))
            })?;
            out.push(src);
        } else {
            out.push(
                usize::try_from(d)
                    .map_err(|_| Error::shape(format!("reshape: negative dim {d}")))?,
            );
        }
    }
    let numel: usize = shape.iter().product();
    let known: usize = out.iter().product();
    if let Some(i) = infer_at {
        if known == 0 || !numel.is_multiple_of(known) {
            return Err(Error::shape(format!(
                "reshape: cannot infer dim for {shape_in:?} from numel {numel}"
            )));
        }
        out[i] = numel / known;
    }
    Ok(out)
}

pub fn reshape(t: &Tensor, shape_in: &[i64], allowzero: bool) -> Result<Tensor> {
    let out = reshape_shape(&t.shape, shape_in, allowzero)?;
    t.reshape(out)
}

/// Output shape of `unsqueeze`; shared by host and device-resident execution.
pub fn unsqueeze_shape(shape: &[usize], axes: &[i64]) -> Result<Vec<usize>> {
    let rank = shape.len();
    let new_rank = rank + axes.len();
    let mut pos: Vec<usize> = axes
        .iter()
        .map(|&a| norm_axis(a, new_rank))
        .collect::<Result<_>>()?;
    pos.sort_unstable();
    for w in pos.windows(2) {
        if w[0] == w[1] {
            return Err(Error::shape(format!("unsqueeze: duplicate axes {axes:?}")));
        }
    }
    let mut out = Vec::with_capacity(new_rank);
    let mut src = 0usize;
    for i in 0..new_rank {
        if pos.contains(&i) {
            out.push(1);
        } else {
            out.push(shape[src]);
            src += 1;
        }
    }
    Ok(out)
}

pub fn unsqueeze(t: &Tensor, axes: &[i64]) -> Result<Tensor> {
    let out = unsqueeze_shape(&t.shape, axes)?;
    Ok(Tensor {
        shape: out,
        data: t.data.clone(),
    })
}

/// Output shape of `squeeze`; shared by host and device-resident execution.
pub fn squeeze_shape(shape: &[usize], axes: Option<&[i64]>) -> Result<Vec<usize>> {
    let rank = shape.len();
    let mut out = Vec::new();
    match axes {
        None => {
            for &d in shape {
                if d != 1 {
                    out.push(d);
                }
            }
        }
        Some(ax) => {
            let mut drop = vec![false; rank];
            for &a in ax {
                let p = norm_axis(a, rank)?;
                if shape[p] != 1 {
                    return Err(Error::shape(format!(
                        "squeeze: axis {a} dim {} != 1",
                        shape[p]
                    )));
                }
                drop[p] = true;
            }
            for (i, &dropped) in drop.iter().enumerate() {
                if !dropped {
                    out.push(shape[i]);
                }
            }
        }
    }
    Ok(out)
}

pub fn squeeze(t: &Tensor, axes: Option<&[i64]>) -> Result<Tensor> {
    let out = squeeze_shape(&t.shape, axes)?;
    Ok(Tensor {
        shape: out,
        data: t.data.clone(),
    })
}
