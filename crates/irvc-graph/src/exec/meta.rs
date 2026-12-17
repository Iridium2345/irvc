//! Host metadata and shape ops.

use irvc_core::{Error, Result, Tensor};

use super::{ExecCtx, const_tensor, ints_arg, req};
use crate::host_ops;
use crate::host_tensor;
use crate::opspec::usizes;

pub(super) fn exec(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Option<Result<Vec<Tensor>>> {
    let out = match ctx.op_type {
        "Constant" => op_constant(ctx),
        "Identity" => req(ins, 0, ctx.op_type, ctx.name).map(|t| vec![t.clone()]),
        "Shape" => op_shape(ctx, ins),
        "Reshape" => op_reshape(ctx, ins),
        "Transpose" => op_transpose(ctx, ins),
        "Unsqueeze" => op_unsqueeze(ctx, ins),
        "Squeeze" => op_squeeze(ctx, ins),
        "Cast" => op_cast(ctx, ins),
        "Range" => op_range(ctx, ins),
        "Expand" => op_expand(ctx, ins),
        "Split" => op_split(ctx, ins),
        _ => return None,
    };
    Some(out)
}

fn op_constant(ctx: &ExecCtx<'_>) -> Result<Vec<Tensor>> {
    let t = const_tensor(ctx.attrs)?.ok_or_else(|| {
        Error::inference(format!("Constant `{}`: missing value tensor", ctx.name))
    })?;
    Ok(vec![t])
}

fn op_shape(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (op, name, attrs) = (ctx.op_type, ctx.name, ctx.attrs);
    let x = req(ins, 0, op, name)?;
    let rank = x.rank() as i64;
    let start = attrs
        .int("start")
        .map(|s| {
            if s < 0 {
                (s + rank).max(0)
            } else {
                s.min(rank)
            }
        })
        .unwrap_or(0);
    let end = attrs
        .int("end")
        .map(|e| {
            if e < 0 {
                (e + rank).max(0)
            } else {
                e.min(rank)
            }
        })
        .unwrap_or(rank);
    let dims: Vec<i64> = x.shape[start as usize..end as usize]
        .iter()
        .map(|&d| d as i64)
        .collect();
    Ok(vec![Tensor::new_i64(vec![dims.len()], dims)?])
}

fn op_reshape(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let sh = req(ins, 1, ctx.op_type, ctx.name)?;
    let allowzero = ctx.attrs.int_or("allowzero", 0) != 0;
    Ok(vec![host_ops::reshape(x, &sh.to_i64_vec()?, allowzero)?])
}

fn op_transpose(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    Ok(vec![host_ops::transpose(
        x,
        ctx.attrs.ints("perm").as_deref(),
    )?])
}

fn op_unsqueeze(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let axes = match ints_arg(ins, 1)? {
        Some(v) => v,
        None => ctx.attrs.required_ints("axes", ctx.op_type)?,
    };
    Ok(vec![host_ops::unsqueeze(x, &axes)?])
}

fn op_squeeze(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let axes = match ints_arg(ins, 1)? {
        Some(v) => Some(v),
        None => ctx.attrs.ints("axes"),
    };
    Ok(vec![host_ops::squeeze(x, axes.as_deref())?])
}

fn op_cast(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let to = ctx
        .attrs
        .int("to")
        .ok_or_else(|| Error::inference(format!("Cast `{}`: missing `to`", ctx.name)))?;
    Ok(vec![host_tensor::cast(x, to)?])
}

fn op_range(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    Ok(vec![host_tensor::range(
        req(ins, 0, op, name)?,
        req(ins, 1, op, name)?,
        req(ins, 2, op, name)?,
    )?])
}

fn op_expand(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let sh = req(ins, 1, ctx.op_type, ctx.name)?;
    Ok(vec![host_ops::expand(x, &sh.to_i64_vec()?)?])
}

fn op_split(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let axis = ctx.attrs.int_or("axis", 0);
    let sizes = match ints_arg(ins, 1)? {
        Some(v) => Some(usizes(&v)?),
        None => match ctx.attrs.ints("split") {
            Some(v) => Some(usizes(&v)?),
            None => None,
        },
    };
    host_ops::split(x, axis, sizes.as_deref(), ctx.n_outputs)
}
