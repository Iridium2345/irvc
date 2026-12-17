//! Elementwise unary and binary kernels.

use irvc_backend::{BinaryOp, DevTensor, UnaryOp};
use irvc_core::{Error, Result, broadcast_shape, broadcast_strides};

use super::MAX_RANK;
use crate::Shader;
use crate::batch::{Launch, grid1, one};
use crate::vk::VkCtx;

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
