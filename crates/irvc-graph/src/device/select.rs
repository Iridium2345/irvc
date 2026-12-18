//! Device execution of comparison, selection and prefix-sum ops.

use irvc_backend::{CmpKind, DevTensor};
use irvc_core::{Error, Result};

use super::{DevCtx, Src};
use crate::exec::ExecCtx;

pub(super) fn exec_kernel(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    match ctx.op_type {
        "Equal" | "Less" | "Greater" => dev_compare(ctx, dc, srcs),
        "Where" => dev_select(ctx, dc, srcs),
        "CumSum" => dev_cumsum(ctx, dc, srcs),
        other => Err(Error::unsupported(other)),
    }
}

fn dev_compare(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let kind = match op {
        "Equal" => CmpKind::Equal,
        "Less" => CmpKind::Less,
        _ => CmpKind::Greater,
    };
    let a = dc.req(srcs, 0, op, name)?;
    let b = dc.req(srcs, 1, op, name)?;
    Ok(vec![dc.dev.compare(kind, a, b)?])
}

fn dev_select(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let cond = dc.req(srcs, 0, op, name)?;
    let x = dc.req(srcs, 1, op, name)?;
    let y = dc.req(srcs, 2, op, name)?;
    Ok(vec![dc.dev.select(cond, x, y)?])
}

fn dev_cumsum(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let x = dc.req(srcs, 0, op, name)?;
    let axis_t = srcs
        .get(1)
        .and_then(|s| s.as_ref().and_then(|v| v.host()))
        .ok_or_else(|| Error::inference(format!("CumSum `{name}`: missing host axis")))?;
    let axis = axis_t
        .to_i64_vec()?
        .first()
        .copied()
        .ok_or_else(|| Error::inference("CumSum: empty axis"))?;
    let rank = x.shape.len();
    let ax = if axis < 0 { axis + rank as i64 } else { axis };
    if ax < 0 || ax >= rank as i64 {
        return Err(Error::shape(format!("CumSum axis {axis} out of range")));
    }
    let exclusive = ctx.attrs.int_or("exclusive", 0) != 0;
    let reverse = ctx.attrs.int_or("reverse", 0) != 0;
    Ok(vec![dc.dev.cumsum(x, ax as usize, exclusive, reverse)?])
}
