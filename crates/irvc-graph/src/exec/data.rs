//! Host data-movement ops: Slice, Gather, Concat, Pad, CumSum, ScatterND.

use irvc_core::{Error, Result, Tensor};

use super::{ExecCtx, ints_arg, opt, req};
use crate::host_ops;
use crate::host_tensor;

pub(super) fn exec(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Option<Result<Vec<Tensor>>> {
    let out = match ctx.op_type {
        "Slice" => op_slice(ctx, ins),
        "Gather" => op_gather(ctx, ins),
        "Concat" => op_concat(ctx, ins),
        "Pad" => op_pad(ctx, ins),
        "CumSum" => op_cumsum(ctx, ins),
        "ScatterND" => op_scatter_nd(ctx, ins),
        _ => return None,
    };
    Some(out)
}

fn op_slice(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (op, name) = (ctx.op_type, ctx.name);
    let x = req(ins, 0, op, name)?;
    let starts = ints_arg(ins, 1)?
        .ok_or_else(|| Error::inference(format!("Slice `{name}`: missing starts")))?;
    let ends = ints_arg(ins, 2)?
        .ok_or_else(|| Error::inference(format!("Slice `{name}`: missing ends")))?;
    let axes = ints_arg(ins, 3)?.unwrap_or_default();
    let steps = ints_arg(ins, 4)?.unwrap_or_default();
    Ok(vec![host_ops::slice(x, &starts, &ends, &axes, &steps)?])
}

fn op_gather(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let d = req(ins, 0, op, name)?;
    let idx = req(ins, 1, op, name)?;
    Ok(vec![host_ops::gather(d, idx, ctx.attrs.int_or("axis", 0))?])
}

fn op_concat(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let name = ctx.name;
    let mut ts = Vec::with_capacity(ins.len());
    for (i, t) in ins.iter().enumerate() {
        ts.push(t.ok_or_else(|| Error::inference(format!("Concat `{name}`: missing input {i}")))?);
    }
    Ok(vec![host_ops::concat(&ts, ctx.attrs.int_or("axis", 0))?])
}

fn op_pad(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (op, name, attrs) = (ctx.op_type, ctx.name, ctx.attrs);
    let x = req(ins, 0, op, name)?;
    let pads = match ints_arg(ins, 1)? {
        Some(v) => v,
        None => attrs
            .ints("pads")
            .ok_or_else(|| Error::inference(format!("Pad `{name}`: missing pads")))?,
    };
    let mode = attrs.string("mode").unwrap_or_else(|| "constant".into());
    let value = match opt(ins, 2) {
        Some(t) => t.as_f32()?.first().copied().unwrap_or(0.0),
        None => attrs.float_or("value", 0.0),
    };
    Ok(vec![host_ops::pad(x, &pads, &mode, value)?])
}

fn op_cumsum(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (op, name, attrs) = (ctx.op_type, ctx.name, ctx.attrs);
    let x = req(ins, 0, op, name)?;
    let axis_t = req(ins, 1, op, name)?;
    let axis = axis_t
        .to_i64_vec()?
        .first()
        .copied()
        .ok_or_else(|| Error::inference("CumSum: empty axis"))?;
    Ok(vec![host_tensor::cumsum(
        x,
        axis,
        attrs.int_or("exclusive", 0) != 0,
        attrs.int_or("reverse", 0) != 0,
    )?])
}

fn op_scatter_nd(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    Ok(vec![host_tensor::scatter_nd(
        req(ins, 0, op, name)?,
        req(ins, 1, op, name)?,
        req(ins, 2, op, name)?,
    )?])
}
