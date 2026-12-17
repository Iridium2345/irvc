//! Reduction and normalization kernels.

use irvc_backend::{DevTensor, LayerNormAttr, ReduceOp};
use irvc_core::{Error, Result, strides};

use super::MAX_RANK;
use crate::Shader;
use crate::batch::{Launch, grid1, one};
use crate::vk::VkCtx;

struct ReducePlan {
    out_shape: Vec<usize>,
    is_red: Vec<bool>,
    rcount: usize,
}

fn reduce_plan(shape: &[usize], axes: &[usize], keepdims: bool) -> Result<ReducePlan> {
    let rank = shape.len();
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan reduce rank > 6"));
    }
    let mut is_red = vec![false; rank];
    if axes.is_empty() {
        for r in is_red.iter_mut() {
            *r = true;
        }
    } else {
        for &a in axes {
            if a >= rank {
                return Err(Error::shape(format!("reduce axis {a} out of range {rank}")));
            }
            is_red[a] = true;
        }
    }
    let mut kept_shape = Vec::new();
    let mut keep_shape = Vec::new();
    let mut rcount = 1usize;
    for (d, &red) in is_red.iter().enumerate() {
        if red {
            rcount = rcount
                .checked_mul(shape[d])
                .ok_or_else(|| Error::shape("reduce count overflow"))?;
            if keepdims {
                keep_shape.push(1);
            }
        } else {
            kept_shape.push(shape[d]);
            keep_shape.push(shape[d]);
        }
    }
    let out_shape = if keepdims { keep_shape } else { kept_shape };
    Ok(ReducePlan {
        out_shape,
        is_red,
        rcount,
    })
}

fn reduce_params(shape: &[usize], plan: &ReducePlan, code: u32) -> Vec<u32> {
    let out_n: usize = plan.out_shape.iter().product();
    let in_strides = strides(shape);
    let mut params = vec![out_n as u32, code, shape.len() as u32];
    for d in 0..MAX_RANK {
        params.push(shape.get(d).copied().unwrap_or(1) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(in_strides.get(d).copied().unwrap_or(0) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(u32::from(plan.is_red.get(d).copied().unwrap_or(false)));
    }
    params.push(plan.rcount.max(1) as u32);
    params
}

pub(crate) fn reduce_op(
    ctx: &mut VkCtx,
    op: ReduceOp,
    x: &DevTensor,
    axes: &[usize],
    keepdims: bool,
) -> Result<DevTensor> {
    let plan = reduce_plan(&x.shape, axes, keepdims)?;
    let out_n: usize = plan.out_shape.iter().product();
    let code = if op == ReduceOp::Mean { 0u32 } else { 1u32 };
    let params = reduce_params(&x.shape, &plan, code);
    let outs = ctx.launch(&Launch {
        shader: Shader::Reduce,
        groups: grid1(out_n)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&plan.out_shape),
    })?;
    one(outs)
}

pub(crate) fn layer_norm_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    scale: &DevTensor,
    bias: &DevTensor,
    attr: &LayerNormAttr,
) -> Result<DevTensor> {
    let rank = x.shape.len();
    if rank == 0 {
        return Err(Error::shape("layer_norm on scalar"));
    }
    let ax = if attr.axis < 0 {
        attr.axis + rank as i64
    } else {
        attr.axis
    };
    if ax < 0 || ax >= rank as i64 {
        return Err(Error::shape(format!(
            "layer_norm axis {} out of range {rank}",
            attr.axis
        )));
    }
    let ax = ax as usize;
    let tail: usize = x.shape[ax..].iter().product();
    let rows = x.numel() / tail.max(1);
    if scale.numel() != tail || bias.numel() != tail {
        return Err(Error::shape(format!(
            "layer_norm scale/bias len {}/{} != tail {tail}",
            scale.numel(),
            bias.numel()
        )));
    }
    let params = [rows as u32, tail as u32, attr.eps.to_bits()];
    let outs = ctx.launch(&Launch {
        shader: Shader::LayerNorm,
        groups: grid1(rows)?,
        ins: [Some(x), Some(scale), Some(bias), None],
        params: &params,
        out_shapes: std::slice::from_ref(&x.shape),
    })?;
    one(outs)
}

pub(crate) fn softmax_op(ctx: &mut VkCtx, x: &DevTensor, axis: i64) -> Result<DevTensor> {
    let rank = x.shape.len();
    let ax = if axis < 0 { axis + rank as i64 } else { axis };
    if ax < 0 || ax >= rank as i64 {
        return Err(Error::shape(format!(
            "softmax axis {axis} out of range {rank}"
        )));
    }
    let ax = ax as usize;
    let outer: usize = x.shape[..ax].iter().product();
    let dim = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    let total = outer * inner;
    let params = [outer as u32, dim as u32, inner as u32];
    let outs = ctx.launch(&Launch {
        shader: Shader::Softmax,
        groups: grid1(total)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&x.shape),
    })?;
    one(outs)
}

pub(crate) fn instance_norm_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    scale: &DevTensor,
    bias: &DevTensor,
    eps: f32,
) -> Result<DevTensor> {
    if x.shape.len() < 2 {
        return Err(Error::shape("instance_norm requires rank >= 2"));
    }
    let c = x.shape[1];
    let sp: usize = x.shape[2..].iter().product();
    if scale.numel() != c || bias.numel() != c {
        return Err(Error::shape(format!(
            "instance_norm scale/bias len {}/{} != channels {c}",
            scale.numel(),
            bias.numel()
        )));
    }
    let rows = x.shape[0] * c;
    let params = [rows as u32, sp as u32, c as u32, eps.to_bits()];
    let outs = ctx.launch(&Launch {
        shader: Shader::InstanceNorm,
        groups: grid1(rows)?,
        ins: [Some(x), Some(scale), Some(bias), None],
        params: &params,
        out_shapes: std::slice::from_ref(&x.shape),
    })?;
    one(outs)
}
