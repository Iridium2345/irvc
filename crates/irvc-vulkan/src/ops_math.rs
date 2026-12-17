//! Vulkan elementwise, reduction, normalization, pooling and resize kernels
//! over device-resident tensors.

use irvc_backend::{BinaryOp, DevTensor, LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp};
use irvc_core::{Error, Result, broadcast_shape, broadcast_strides, strides};

use crate::Shader;
use crate::batch::Launch;
use crate::vk::VkCtx;

const MAX_RANK: usize = 6;

fn grid1(total: usize) -> Result<[u32; 3]> {
    if total == 0 {
        return Err(Error::shape("dispatch with zero elements"));
    }
    let groups = u32::try_from(total.div_ceil(64)).map_err(|_| Error::shape("grid overflow"))?;
    Ok([groups, 1, 1])
}

fn one(mut outs: Vec<DevTensor>) -> Result<DevTensor> {
    outs.pop()
        .ok_or_else(|| Error::backend("vulkan dispatch returned no output"))
}

pub(crate) fn unary_op(ctx: &mut VkCtx, op: UnaryOp, x: &DevTensor) -> Result<DevTensor> {
    let (code, alpha): (u32, f32) = match op {
        UnaryOp::Neg => (0, 0.0),
        UnaryOp::Exp => (1, 0.0),
        UnaryOp::Sqrt => (2, 0.0),
        UnaryOp::Erf => (3, 0.0),
        UnaryOp::Tanh => (4, 0.0),
        UnaryOp::Sigmoid => (5, 0.0),
        UnaryOp::Relu => (6, 0.0),
        UnaryOp::LeakyRelu(a) => (7, a),
        UnaryOp::Sin => (8, 0.0),
    };
    let n = x.numel();
    let params = [n as u32, code, alpha.to_bits()];
    let outs = ctx.launch(&Launch {
        shader: Shader::Unary,
        groups: grid1(n)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&x.shape),
    })?;
    one(outs)
}

pub(crate) fn binary_op(
    ctx: &mut VkCtx,
    op: BinaryOp,
    a: &DevTensor,
    b: &DevTensor,
) -> Result<DevTensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let rank = out_shape.len();
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan binary rank > 6"));
    }
    let sa = broadcast_strides(&a.shape, &out_shape)?;
    let sb = broadcast_strides(&b.shape, &out_shape)?;
    let code: u32 = match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Pow => 4,
        BinaryOp::Mod => 5,
    };
    let n: usize = out_shape.iter().product();
    let mut params = vec![n as u32, code, rank as u32];
    for d in 0..MAX_RANK {
        params.push(out_shape.get(d).copied().unwrap_or(1) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(sa.get(d).copied().unwrap_or(0) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(sb.get(d).copied().unwrap_or(0) as u32);
    }
    let outs = ctx.launch(&Launch {
        shader: Shader::Binary,
        groups: grid1(n)?,
        ins: [Some(a), Some(b), None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

pub(crate) fn reduce_op(
    ctx: &mut VkCtx,
    op: ReduceOp,
    x: &DevTensor,
    axes: &[usize],
    keepdims: bool,
) -> Result<DevTensor> {
    let rank = x.shape.len();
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
                .checked_mul(x.shape[d])
                .ok_or_else(|| Error::shape("reduce count overflow"))?;
            if keepdims {
                keep_shape.push(1);
            }
        } else {
            kept_shape.push(x.shape[d]);
            keep_shape.push(x.shape[d]);
        }
    }
    let out_shape = if keepdims { keep_shape } else { kept_shape };
    let out_n: usize = out_shape.iter().product();
    let in_strides = strides(&x.shape);
    let code = if op == ReduceOp::Mean { 0u32 } else { 1u32 };
    let mut params = vec![out_n as u32, code, rank as u32];
    for d in 0..MAX_RANK {
        params.push(x.shape.get(d).copied().unwrap_or(1) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(in_strides.get(d).copied().unwrap_or(0) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(u32::from(is_red.get(d).copied().unwrap_or(false)));
    }
    params.push(rcount.max(1) as u32);
    let outs = ctx.launch(&Launch {
        shader: Shader::Reduce,
        groups: grid1(out_n)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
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

pub(crate) fn average_pool_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    attr: &PoolAttr,
) -> Result<DevTensor> {
    if x.shape.len() != 4 {
        return Err(Error::unsupported("vulkan AveragePool rank != 4"));
    }
    if attr.kernel_shape.len() < 2 || attr.strides.len() < 2 || attr.pads.len() < 4 {
        return Err(Error::params("AveragePool attrs incomplete"));
    }
    let (n, c, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (kh, kw) = (attr.kernel_shape[0], attr.kernel_shape[1]);
    let (sh, sw) = (attr.strides[0], attr.strides[1]);
    let (pt, pl, pb, pr) = (attr.pads[0], attr.pads[1], attr.pads[2], attr.pads[3]);
    let oh = (h + pt + pb - kh) / sh + 1;
    let ow = (wd + pl + pr - kw) / sw + 1;
    let total = n * c * oh * ow;
    let params = [
        total as u32,
        c as u32,
        h as u32,
        wd as u32,
        kh as u32,
        kw as u32,
        sh as u32,
        sw as u32,
        pt as u32,
        pl as u32,
        oh as u32,
        ow as u32,
    ];
    let out_shape = vec![n, c, oh, ow];
    let outs = ctx.launch(&Launch {
        shader: Shader::AvgPool,
        groups: grid1(total)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

pub(crate) fn resize_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    scales: &[f32],
    attr: &ResizeAttr,
) -> Result<DevTensor> {
    if attr.mode != "nearest" {
        return Err(Error::unsupported(&format!("Resize mode {}", attr.mode)));
    }
    if attr.coordinate_transformation_mode != "asymmetric" {
        return Err(Error::unsupported(&format!(
            "Resize coordinate_transformation_mode {}",
            attr.coordinate_transformation_mode
        )));
    }
    if attr.nearest_mode != "floor" {
        return Err(Error::unsupported(&format!(
            "Resize nearest_mode {}",
            attr.nearest_mode
        )));
    }
    let rank = x.shape.len();
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan Resize rank > 6"));
    }
    if scales.len() != rank {
        return Err(Error::shape(format!(
            "resize scales len {} != rank {rank}",
            scales.len()
        )));
    }
    let out_shape: Vec<usize> = x
        .shape
        .iter()
        .zip(scales)
        .map(|(&d, &s)| (d as f32 * s).floor() as usize)
        .collect();
    let total: usize = out_shape.iter().product();
    let in_strides = strides(&x.shape);
    let mut params = vec![total as u32, rank as u32];
    for d in 0..MAX_RANK {
        params.push(x.shape.get(d).copied().unwrap_or(1) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(in_strides.get(d).copied().unwrap_or(0) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(out_shape.get(d).copied().unwrap_or(1) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(scales.get(d).unwrap_or(&1.0).to_bits());
    }
    let outs = ctx.launch(&Launch {
        shader: Shader::Resize,
        groups: grid1(total)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}
