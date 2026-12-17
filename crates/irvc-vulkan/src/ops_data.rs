//! Device coordinate data-movement ops: Pad, Slice, Transpose.
//!
//! Each op validates its plan, packs the per-dimension push-constant layout of
//! its shader (rank up to [`MAX_RANK`]) and records the dispatch. Concat and
//! Gather live in [`crate::ops_join`].

use irvc_backend::{DevTensor, PadSpec, SliceSpec};
use irvc_core::{Error, Result, strides};

use crate::Shader;
use crate::batch::{Launch, grid1, one};
use crate::vk::VkCtx;

/// Largest tensor rank the coordinate shaders (pad/slice/transpose) accept.
pub(crate) const MAX_RANK: usize = irvc_backend::DEVICE_MAX_RANK;

pub(crate) fn to_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::shape(format!("vulkan data op value {v} exceeds u32")))
}

pub(crate) fn to_i32(v: i64) -> Result<u32> {
    i32::try_from(v)
        .map(|x| x as u32)
        .map_err(|_| Error::shape(format!("vulkan data op value {v} exceeds i32")))
}

pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub(crate) fn check_rank(op: &str, rank: usize) -> Result<()> {
    if rank > MAX_RANK {
        return Err(Error::unsupported(&format!(
            "vulkan {op} rank > {MAX_RANK}"
        )));
    }
    Ok(())
}

/// Append the dims of `shape` padded to `MAX_RANK` words.
fn push_dims(params: &mut Vec<u32>, shape: &[usize]) -> Result<()> {
    for d in 0..MAX_RANK {
        params.push(to_u32(shape.get(d).copied().unwrap_or(1))?);
    }
    Ok(())
}

pub(crate) fn pad_op(ctx: &mut VkCtx, x: &DevTensor, spec: &PadSpec) -> Result<DevTensor> {
    let rank = x.shape.len();
    check_rank("pad", rank)?;
    if spec.pads.len() != 2 * rank || spec.out_shape.len() != rank {
        return Err(Error::shape(format!(
            "vulkan pad: pads {} / out_shape {} mismatch rank {rank}",
            spec.pads.len(),
            spec.out_shape.len()
        )));
    }
    let total = numel(&spec.out_shape);
    let in_strides = strides(&x.shape);
    let mut params = vec![to_u32(total)?, to_u32(rank)?, spec.fill.to_bits()];
    push_dims(&mut params, &spec.out_shape)?;
    for d in 0..MAX_RANK {
        params.push(to_i32(spec.pads.get(d).copied().unwrap_or(0))?);
    }
    push_dims(&mut params, &x.shape)?;
    for d in 0..MAX_RANK {
        params.push(to_u32(in_strides.get(d).copied().unwrap_or(0))?);
    }
    let outs = ctx.launch(&Launch {
        shader: Shader::Pad,
        groups: grid1(total)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&spec.out_shape),
    })?;
    one(outs)
}

pub(crate) fn slice_op(ctx: &mut VkCtx, x: &DevTensor, spec: &SliceSpec) -> Result<DevTensor> {
    let rank = x.shape.len();
    check_rank("slice", rank)?;
    if spec.out_shape.len() != rank || spec.starts.len() != rank || spec.steps.len() != rank {
        return Err(Error::shape(format!(
            "vulkan slice: spec rank mismatch input rank {rank}"
        )));
    }
    let in_strides = strides(&x.shape);
    let mut base = 0i64;
    let mut steps = Vec::with_capacity(rank);
    for (d, &st) in in_strides.iter().enumerate() {
        base += spec.starts[d] * st as i64;
        steps.push(spec.steps[d] * st as i64);
    }
    let total = numel(&spec.out_shape);
    let mut params = vec![to_u32(total)?, to_u32(rank)?, to_i32(base)?];
    push_dims(&mut params, &spec.out_shape)?;
    for d in 0..MAX_RANK {
        params.push(to_i32(steps.get(d).copied().unwrap_or(0))?);
    }
    let outs = ctx.launch(&Launch {
        shader: Shader::Slice,
        groups: grid1(total)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&spec.out_shape),
    })?;
    one(outs)
}

pub(crate) fn transpose_op(ctx: &mut VkCtx, x: &DevTensor, perm: &[usize]) -> Result<DevTensor> {
    let rank = x.shape.len();
    check_rank("transpose", rank)?;
    if perm.len() != rank {
        return Err(Error::shape(format!(
            "transpose: perm {perm:?} rank != {rank}"
        )));
    }
    let mut seen = vec![false; rank];
    for &p in perm {
        if p >= rank {
            return Err(Error::shape(format!(
                "transpose: perm entry {p} out of range for rank {rank}"
            )));
        }
        if seen[p] {
            return Err(Error::shape(format!(
                "transpose: duplicated dim in perm {perm:?}"
            )));
        }
        seen[p] = true;
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    let in_strides = strides(&x.shape);
    let total = numel(&out_shape);
    let mut params = vec![to_u32(total)?, to_u32(rank)?];
    push_dims(&mut params, &out_shape)?;
    for d in 0..MAX_RANK {
        let st = perm.get(d).map(|&p| in_strides[p]).unwrap_or(0);
        params.push(to_u32(st)?);
    }
    let outs = ctx.launch(&Launch {
        shader: Shader::Transpose,
        groups: grid1(total)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}
