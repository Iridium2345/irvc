//! Comparison, selection, prefix-sum and fill kernels.

use irvc_backend::{CmpKind, DevTensor};
use irvc_core::{Error, Result, broadcast_shape, broadcast_strides};

use super::MAX_RANK;
use crate::Shader;
use crate::batch::{Launch, grid1, one};
use crate::vk::VkCtx;

/// Push the broadcast strides of one operand over `out_shape`.
fn push_strides(params: &mut Vec<u32>, shape: &[usize], out: &[usize]) -> Result<()> {
    let st = broadcast_strides(shape, out)?;
    for d in 0..MAX_RANK {
        params.push(st.get(d).copied().unwrap_or(0) as u32);
    }
    Ok(())
}

pub(crate) fn compare_op(
    ctx: &mut VkCtx,
    op: CmpKind,
    a: &DevTensor,
    b: &DevTensor,
) -> Result<DevTensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let rank = out_shape.len();
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan compare rank > 6"));
    }
    let code: u32 = match op {
        CmpKind::Equal => 0,
        CmpKind::Less => 1,
        CmpKind::Greater => 2,
    };
    let n: usize = out_shape.iter().product();
    let mut params = vec![n as u32, code, rank as u32];
    for d in 0..MAX_RANK {
        params.push(out_shape.get(d).copied().unwrap_or(1) as u32);
    }
    push_strides(&mut params, &a.shape, &out_shape)?;
    push_strides(&mut params, &b.shape, &out_shape)?;
    let outs = ctx.launch(&Launch {
        shader: Shader::Cmp,
        groups: grid1(n)?,
        ins: [Some(a), Some(b), None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

pub(crate) fn select_op(
    ctx: &mut VkCtx,
    cond: &DevTensor,
    x: &DevTensor,
    y: &DevTensor,
) -> Result<DevTensor> {
    let cx = broadcast_shape(&cond.shape, &x.shape)?;
    let out_shape = broadcast_shape(&cx, &y.shape)?;
    let rank = out_shape.len();
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan select rank > 6"));
    }
    let n: usize = out_shape.iter().product();
    let mut params = vec![n as u32, rank as u32];
    for d in 0..MAX_RANK {
        params.push(out_shape.get(d).copied().unwrap_or(1) as u32);
    }
    push_strides(&mut params, &cond.shape, &out_shape)?;
    push_strides(&mut params, &x.shape, &out_shape)?;
    push_strides(&mut params, &y.shape, &out_shape)?;
    let outs = ctx.launch(&Launch {
        shader: Shader::Select,
        groups: grid1(n)?,
        ins: [Some(cond), Some(x), Some(y), None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

pub(crate) fn cumsum_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    axis: usize,
    exclusive: bool,
    reverse: bool,
) -> Result<DevTensor> {
    let rank = x.shape.len();
    if axis >= rank {
        return Err(Error::shape(format!("cumsum axis {axis} >= rank {rank}")));
    }
    let outer: usize = x.shape[..axis].iter().product();
    let depth = x.shape[axis];
    let inner: usize = x.shape[axis + 1..].iter().product();
    let lines = outer * inner;
    let params = [
        outer as u32,
        depth as u32,
        inner as u32,
        u32::from(exclusive),
        u32::from(reverse),
    ];
    let outs = ctx.launch(&Launch {
        shader: Shader::CumSum,
        groups: grid1(lines)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&x.shape),
    })?;
    one(outs)
}
