//! Host comparison and selection ops.

use irvc_core::{Result, Tensor};

use super::{ExecCtx, const_tensor, req};
use crate::host_ops;
use crate::host_tensor::{self, CmpOp};

pub(super) fn exec(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Option<Result<Vec<Tensor>>> {
    let out = match ctx.op_type {
        "Where" => op_where(ctx, ins),
        "Equal" => op_compare(ctx, ins, CmpOp::Equal),
        "Less" => op_compare(ctx, ins, CmpOp::Less),
        "Greater" => op_compare(ctx, ins, CmpOp::Greater),
        "ConstantOfShape" => op_constant_of_shape(ctx, ins),
        _ => return None,
    };
    Some(out)
}

fn op_where(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    Ok(vec![host_tensor::where_sel(
        req(ins, 0, op, name)?,
        req(ins, 1, op, name)?,
        req(ins, 2, op, name)?,
    )?])
}

fn op_compare(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>], cmp: CmpOp) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    Ok(vec![host_tensor::compare(
        cmp,
        req(ins, 0, op, name)?,
        req(ins, 1, op, name)?,
    )?])
}

fn op_constant_of_shape(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let sh = req(ins, 0, ctx.op_type, ctx.name)?;
    let v = const_tensor(ctx.attrs)?;
    Ok(vec![host_ops::constant_of_shape(sh, v.as_ref())?])
}
