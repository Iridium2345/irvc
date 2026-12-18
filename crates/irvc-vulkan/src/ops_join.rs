//! Device joining data-movement ops: Concat and Gather.
//!
//! `Concat` allocates its output once and records one block-copy dispatch per
//! input into that shared buffer; `Gather` reads its index list from a `u32`
//! word slot and has no rank limit.

use irvc_backend::DevTensor;
use irvc_core::{Error, Result};

use crate::Shader;
use crate::batch::{Dispatch, Launch, grid1, one};
use crate::ops_data::{check_rank, numel, to_u32};
use crate::vk::VkCtx;

/// Validate a concat's inputs and return its output shape plus the extent of
/// every input along `axis`.
fn concat_shapes(inputs: &[&DevTensor], axis: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    let Some(first) = inputs.first() else {
        return Err(Error::shape("concat: no inputs"));
    };
    let rank = first.shape.len();
    check_rank("concat", rank)?;
    if axis >= rank {
        return Err(Error::shape(format!(
            "axis {axis} out of range for rank {rank}"
        )));
    }
    let mut depths = Vec::with_capacity(inputs.len());
    for t in inputs {
        if t.shape.len() != rank {
            return Err(Error::shape("concat: rank mismatch"));
        }
        for d in 0..rank {
            if d != axis && t.shape[d] != first.shape[d] {
                return Err(Error::shape(format!("concat: dim {d} mismatch")));
            }
        }
        depths.push(t.shape[axis]);
    }
    let mut out_shape = first.shape.clone();
    out_shape[axis] = depths.iter().sum();
    Ok((out_shape, depths))
}

/// Record one block-copy dispatch per non-empty input into `out`.
fn record_copies(
    ctx: &mut VkCtx,
    out: &DevTensor,
    inputs: &[&DevTensor],
    depths: &[usize],
    axis: usize,
) -> Result<()> {
    let first = inputs[0].shape.as_slice();
    let out_depth: usize = depths.iter().sum();
    let outer: usize = first[..axis].iter().product();
    let inner: usize = first[axis + 1..].iter().product();
    let mut offset = 0usize;
    for (t, &depth) in inputs.iter().zip(depths) {
        if depth > 0 {
            let n = outer * depth * inner;
            let params = [
                to_u32(n)?,
                to_u32(depth * inner)?,
                to_u32(out_depth * inner)?,
                to_u32(offset * inner)?,
            ];
            ctx.launch_into(
                &[out],
                &Dispatch {
                    shader: Shader::Copy,
                    groups: grid1(n)?,
                    ins: [Some(*t), None, None, None],
                    params: &params,
                },
            )?;
        }
        offset += depth;
    }
    Ok(())
}

pub(crate) fn concat_op(ctx: &mut VkCtx, inputs: &[&DevTensor], axis: usize) -> Result<DevTensor> {
    let (out_shape, depths) = concat_shapes(inputs, axis)?;
    let (id, _buf) = ctx.new_slot(numel(&out_shape))?;
    let out = ctx.handle(id, out_shape);
    if let Err(e) = record_copies(ctx, &out, inputs, &depths, axis) {
        ctx.drop_slot(id);
        return Err(e);
    }
    Ok(out)
}

/// Range-checked, negative-normalized `u32` index words for a gather.
fn gather_words(indices: &[i64], dim: usize) -> Result<Vec<u32>> {
    if indices.is_empty() {
        return Err(Error::shape("gather: empty indices"));
    }
    let mut words = Vec::with_capacity(indices.len());
    for &ii in indices {
        let mut a = ii;
        if a < 0 {
            a += dim as i64;
        }
        if a < 0 || a >= dim as i64 {
            return Err(Error::shape(format!(
                "gather: index {ii} out of range for dim {dim}"
            )));
        }
        words.push(to_u32(a as usize)?);
    }
    Ok(words)
}

pub(crate) fn gather_op(
    ctx: &mut VkCtx,
    data: &DevTensor,
    indices: &[i64],
    indices_shape: &[usize],
    axis: usize,
) -> Result<DevTensor> {
    let rank = data.shape.len();
    if axis >= rank {
        return Err(Error::shape(format!(
            "axis {axis} out of range for rank {rank}"
        )));
    }
    let dim = data.shape[axis];
    let words = gather_words(indices, dim)?;
    let outer: usize = data.shape[..axis].iter().product();
    let inner: usize = data.shape[axis + 1..].iter().product();
    let mut out_shape = data.shape[..axis].to_vec();
    out_shape.extend_from_slice(indices_shape);
    out_shape.extend_from_slice(&data.shape[axis + 1..]);
    let total = outer * words.len() * inner;
    let params = [
        to_u32(total)?,
        to_u32(words.len())?,
        to_u32(dim)?,
        to_u32(inner)?,
    ];
    let idx_slot = ctx.upload_words(&words)?;
    let launched = ctx.launch(&Launch {
        shader: Shader::Gather,
        groups: grid1(total)?,
        ins: [Some(data), Some(&idx_slot), None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    });
    ctx.release(idx_slot);
    one(launched?)
}
