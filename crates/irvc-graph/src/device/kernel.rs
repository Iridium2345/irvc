use irvc_backend::DevTensor;
use irvc_core::{Error, Result, Tensor};

use super::ops;
use super::{DevCtx, DevPlan, Src, Val};
use crate::device_data;
use crate::exec::ExecCtx;
use crate::host_ops;
use crate::opspec;
use irvc_backend::UnaryOp;

/// Execute a device-planned node; returns the node outputs in device memory
/// (except `Shape`/`Cast`-like metadata results, which are host tensors).
pub(crate) fn exec_dev(
    ctx: &ExecCtx<'_>,
    dc: &mut DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
    plan: DevPlan,
) -> Result<Vec<Val>> {
    let op = ctx.op_type;
    if let DevPlan::Data(p) = &plan {
        return device_data::exec(ctx, dc, srcs, p);
    }
    if op == "Identity" {
        let x = dc.req(srcs, 0, op, ctx.name)?;
        let out = dc.dev.view(x, x.shape.clone())?;
        return Ok(vec![Val::Dev(out)]);
    }
    if op == "Shape" {
        let x = dc.req(srcs, 0, op, ctx.name)?;
        let dims = opspec::shape_dims(ctx.attrs, &x.shape, ctx.name)?;
        return Ok(vec![Val::Host(Tensor::new_i64(vec![dims.len()], dims)?)]);
    }
    if op == "Cast" {
        let x = dc.req(srcs, 0, op, ctx.name)?;
        let out = dc.dev.view(x, x.shape.clone())?;
        return Ok(vec![Val::Dev(out)]);
    }
    if matches!(op, "Reshape" | "Unsqueeze" | "Squeeze") {
        let out = exec_meta(ctx, dc, srcs)?;
        return Ok(vec![Val::Dev(out)]);
    }
    ensure_data(op, dc, srcs)?;
    let out = exec_kernel(ctx, dc, srcs)?;
    Ok(out.into_iter().map(Val::Dev).collect())
}

/// Data inputs a device kernel reads as device tensors.
fn data_inputs(op: &str) -> Vec<usize> {
    match op {
        "LeakyRelu" | "ReduceMean" | "ReduceSum" | "Softmax" | "AveragePool" | "Resize" => vec![0],
        "LayerNormalization" | "InstanceNormalization" => vec![0, 1, 2],
        "Conv" | "ConvTranspose" | "Gemm" => vec![0, 1, 2],
        "MatMul" => vec![0, 1],
        "GRU" => vec![0, 1, 2, 3],
        _ if opspec::unary_from_name(op).is_some() => vec![0],
        _ if opspec::binary_from_name(op).is_some() => vec![0, 1],
        _ => Vec::new(),
    }
}

fn ensure_data(op: &str, dc: &mut DevCtx<'_>, srcs: &[Option<Src<'_>>]) -> Result<()> {
    let idxs = data_inputs(op);
    dc.ensure(&idxs, srcs)
}

fn exec_meta(ctx: &ExecCtx<'_>, dc: &DevCtx<'_>, srcs: &[Option<Src<'_>>]) -> Result<DevTensor> {
    let op = ctx.op_type;
    let x = dc.req(srcs, 0, op, ctx.name)?;
    let host_ints = |i: usize| -> Result<Option<Vec<i64>>> {
        match srcs.get(i) {
            Some(Some(src)) => match src.host() {
                Some(t) => Ok(Some(t.to_i64_vec()?)),
                None => Err(Error::inference(format!(
                    "{op} `{}`: input {i} must be host-resident",
                    ctx.name
                ))),
            },
            _ => Ok(None),
        }
    };
    let shape = match op {
        "Reshape" => {
            let sh = host_ints(1)?
                .ok_or_else(|| Error::inference(format!("{op} `{}`: missing input 1", ctx.name)))?;
            let allowzero = ctx.attrs.int_or("allowzero", 0) != 0;
            host_ops::reshape_shape(&x.shape, &sh, allowzero)?
        }
        "Unsqueeze" => {
            let axes = match host_ints(1)? {
                Some(v) => v,
                None => ctx.attrs.required_ints("axes", op)?,
            };
            host_ops::unsqueeze_shape(&x.shape, &axes)?
        }
        "Squeeze" => {
            let axes = host_ints(1)?;
            host_ops::squeeze_shape(&x.shape, axes.as_deref())?
        }
        other => return Err(Error::unsupported(other)),
    };
    dc.dev.view(x, shape)
}

fn exec_kernel(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    if let Some(u) = opspec::unary_from_name(op) {
        let x = dc.req(srcs, 0, op, name)?;
        return Ok(vec![dc.dev.unary(u, x)?]);
    }
    if op == "LeakyRelu" {
        let x = dc.req(srcs, 0, op, name)?;
        let alpha = ctx.attrs.float_or("alpha", 0.01);
        return Ok(vec![dc.dev.unary(UnaryOp::LeakyRelu(alpha), x)?]);
    }
    if let Some(b) = opspec::binary_from_name(op) {
        let a = dc.req(srcs, 0, op, name)?;
        let c = dc.req(srcs, 1, op, name)?;
        return Ok(vec![dc.dev.binary(b, a, c)?]);
    }
    ops::exec_kernel_edge(ctx, dc, srcs)
}
