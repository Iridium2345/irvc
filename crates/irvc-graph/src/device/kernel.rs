use irvc_backend::DevTensor;
use irvc_core::{Error, Result, Tensor};

use super::ops;
use super::{DevCtx, DevPlan, Src, Val};
use crate::device_data;
use crate::exec::ExecCtx;
use crate::host_ops;
use crate::opspec;
use irvc_backend::{BinaryOp, UnaryOp};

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
    if op == "BatchNormalization" {
        prepare_batch_norm(ctx, dc, srcs)?;
    }
    let out = exec_kernel(ctx, dc, srcs)?;
    Ok(out.into_iter().map(Val::Dev).collect())
}

/// Affine factors of a device BatchNormalization: `y = x * f + b` with
/// `f = scale / sqrt(var + eps)` and `b = bias - mean * f`, computed once on
/// the host and uploaded under derived weight names so later runs reuse them.
fn prepare_batch_norm(
    ctx: &ExecCtx<'_>,
    dc: &mut DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<()> {
    let (op, name) = (ctx.op_type, ctx.name);
    let x_shape = srcs
        .first()
        .and_then(|s| s.as_ref())
        .and_then(|s| s.shape())
        .ok_or_else(|| Error::inference(format!("{op} `{name}`: missing input 0")))?
        .to_vec();
    if x_shape.len() < 2 {
        return Err(Error::shape(format!(
            "{op} `{name}`: rank must be >= 2, got {}",
            x_shape.len()
        )));
    }
    let c = x_shape[1];
    let eps = ctx.attrs.float_or("epsilon", 1e-5);
    let scale = host_param(srcs, 1, op, name)?.as_f32()?;
    let bias = host_param(srcs, 2, op, name)?.as_f32()?;
    let mean = host_param(srcs, 3, op, name)?.as_f32()?;
    let var = host_param(srcs, 4, op, name)?.as_f32()?;
    if scale.len() != c || bias.len() != c || mean.len() != c || var.len() != c {
        return Err(Error::shape(format!(
            "{op} `{name}`: parameter length {} != channel dim {c}",
            scale.len()
        )));
    }
    let (f, b) = host_ops::bn_affine(scale, bias, mean, var, eps);
    let mut shape = vec![1usize; x_shape.len()];
    shape[1] = c;
    dc.upload_derived(&format!("{name}#bn_f"), &Tensor::new_f32(shape.clone(), f)?)?;
    dc.upload_derived(&format!("{name}#bn_b"), &Tensor::new_f32(shape, b)?)?;
    Ok(())
}

fn host_param<'b>(
    srcs: &'b [Option<Src<'_>>],
    i: usize,
    op: &str,
    name: &str,
) -> Result<&'b Tensor> {
    match srcs.get(i) {
        Some(Some(s)) => s.host().ok_or_else(|| {
            Error::inference(format!("{op} `{name}`: input {i} must be host-resident"))
        }),
        _ => Err(Error::inference(format!(
            "{op} `{name}`: missing input {i}"
        ))),
    }
}

/// Data inputs a device kernel reads as device tensors.
fn data_inputs(op: &str) -> Vec<usize> {
    match op {
        "LeakyRelu" | "ReduceMean" | "ReduceSum" | "Softmax" | "AveragePool" | "Resize" => vec![0],
        "LayerNormalization" | "InstanceNormalization" => vec![0, 1, 2],
        "Conv" | "ConvTranspose" | "Gemm" => vec![0, 1, 2],
        "MatMul" => vec![0, 1],
        "GRU" => vec![0, 1, 2, 3],
        "BatchNormalization" => vec![0],
        "Equal" | "Less" | "Greater" => vec![0, 1],
        "Where" => vec![0, 1, 2],
        "CumSum" => vec![0],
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
    if op == "BatchNormalization" {
        let x = dc.req(srcs, 0, op, name)?;
        let f = dc.weight(&format!("{name}#bn_f"))?;
        let b = dc.weight(&format!("{name}#bn_b"))?;
        let t = dc.dev.binary(BinaryOp::Mul, x, f)?;
        let out = dc.dev.binary(BinaryOp::Add, &t, b)?;
        dc.dev.release(t);
        return Ok(vec![out]);
    }
    ops::exec_kernel_edge(ctx, dc, srcs)
}
