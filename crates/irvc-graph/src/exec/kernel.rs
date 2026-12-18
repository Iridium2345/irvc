//! Backend kernel dispatch and BatchNormalization host fallback.

use irvc_backend::UnaryOp;
use irvc_core::{Error, Result, Tensor};

use super::{ExecCtx, ints_arg, opt, req};
use crate::host_ops::{self, BatchNormParams};
use crate::opspec;

pub(super) fn exec(
    ctx: &ExecCtx<'_>,
    ins: &[Option<&Tensor>],
    ins_names: &[String],
) -> Option<Result<Vec<Tensor>>> {
    let out = match ctx.op_type {
        "LeakyRelu" => op_leaky_relu(ctx, ins),
        "ReduceMean" | "ReduceSum" => exec_reduce(ctx, ins),
        "Softmax" => op_softmax(ctx, ins),
        "LayerNormalization" => exec_layer_norm(ctx, ins),
        "InstanceNormalization" => op_instance_norm(ctx, ins),
        "Conv" => exec_conv(ctx, ins),
        "ConvTranspose" => exec_conv_transpose(ctx, ins),
        "MatMul" => op_matmul(ctx, ins),
        "Gemm" => op_gemm(ctx, ins),
        "AveragePool" => op_average_pool(ctx, ins),
        "GRU" => exec_gru(ctx, ins, ins_names),
        "Resize" => exec_resize(ctx, ins),
        "BatchNormalization" => op_batch_norm(ctx, ins),
        _ => return None,
    };
    Some(out)
}

fn op_leaky_relu(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let alpha = ctx.attrs.float_or("alpha", 0.01);
    Ok(vec![ctx.backend.unary(
        UnaryOp::LeakyRelu(alpha),
        req(ins, 0, ctx.op_type, ctx.name)?,
    )?])
}

fn op_softmax(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    Ok(vec![ctx.backend.softmax(
        req(ins, 0, ctx.op_type, ctx.name)?,
        ctx.attrs.int_or("axis", -1),
    )?])
}

fn op_instance_norm(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let eps = ctx.attrs.float_or("epsilon", 1e-5);
    Ok(vec![ctx.backend.instance_norm(
        req(ins, 0, op, name)?,
        req(ins, 1, op, name)?,
        req(ins, 2, op, name)?,
        eps,
    )?])
}

fn op_matmul(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    Ok(vec![
        ctx.backend
            .matmul(req(ins, 0, op, name)?, req(ins, 1, op, name)?)?,
    ])
}

fn op_gemm(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (op, name, attrs) = (ctx.op_type, ctx.name, ctx.attrs);
    let attr = opspec::gemm_attr(attrs);
    Ok(vec![ctx.backend.gemm(
        req(ins, 0, op, name)?,
        req(ins, 1, op, name)?,
        opt(ins, 2),
        &attr,
    )?])
}

fn op_average_pool(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (op, name, attrs) = (ctx.op_type, ctx.name, ctx.attrs);
    let x = req(ins, 0, op, name)?;
    let attr = opspec::pool_attr(attrs, op, x.rank())?;
    Ok(vec![ctx.backend.average_pool(x, &attr)?])
}

fn op_batch_norm(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (op, name, attrs) = (ctx.op_type, ctx.name, ctx.attrs);
    let eps = attrs.float_or("epsilon", 1e-5);
    let params = BatchNormParams {
        scale: req(ins, 1, op, name)?,
        bias: req(ins, 2, op, name)?,
        mean: req(ins, 3, op, name)?,
        var: req(ins, 4, op, name)?,
        eps,
    };
    Ok(vec![host_ops::batch_norm(req(ins, 0, op, name)?, &params)?])
}

fn exec_reduce(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let x = req(ins, 0, op, ctx.name)?;
    let axes_in = ints_arg(ins, 1)?;
    let Some((rop, axes)) = opspec::reduce_plan(ctx.attrs, op, x.rank(), axes_in)? else {
        return Ok(vec![x.clone()]);
    };
    let keepdims = ctx.attrs.int_or("keepdims", 1) != 0;
    Ok(vec![ctx.backend.reduce(rop, x, &axes, keepdims)?])
}

fn exec_layer_norm(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let attr = opspec::layer_norm_attr(ctx.attrs);
    let y = ctx.backend.layer_norm(
        req(ins, 0, ctx.op_type, ctx.name)?,
        req(ins, 1, ctx.op_type, ctx.name)?,
        req(ins, 2, ctx.op_type, ctx.name)?,
        &attr,
    )?;
    if ctx.n_outputs > 1 {
        return Err(Error::unsupported("LayerNormalization extra outputs"));
    }
    Ok(vec![y])
}

fn exec_conv(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let w = req(ins, 1, ctx.op_type, ctx.name)?;
    let b = opt(ins, 2);
    let attr = opspec::conv_attr(ctx.attrs, x.rank(), &w.shape, ctx.epilogue)?;
    Ok(vec![ctx.backend.conv(x, w, b, &attr)?])
}

fn exec_conv_transpose(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let w = req(ins, 1, ctx.op_type, ctx.name)?;
    let b = opt(ins, 2);
    let attr = opspec::conv_transpose_attr(ctx.attrs, x.rank(), &w.shape)?;
    Ok(vec![ctx.backend.conv_transpose(x, w, b, &attr)?])
}

fn exec_gru(
    ctx: &ExecCtx<'_>,
    ins: &[Option<&Tensor>],
    ins_names: &[String],
) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let x = req(ins, 0, op, ctx.name)?;
    let w = req(ins, 1, op, ctx.name)?;
    let r = req(ins, 2, op, ctx.name)?;
    let b = req(ins, 3, op, ctx.name)?;
    if opt(ins, 4).is_some() {
        return Err(Error::unsupported("GRU sequence_lens"));
    }
    if let Some(h0) = opt(ins, 5)
        && h0.as_f32()?.iter().any(|&v| v != 0.0)
    {
        return Err(Error::unsupported("GRU nonzero initial_h"));
    }
    let _ = ins_names;
    let attr = opspec::gru_attr(ctx.attrs)?;
    let out = ctx.backend.gru(x, w, r, b, &attr)?;
    let mut v = vec![out.y];
    if ctx.n_outputs > 1 {
        v.push(out.y_h);
    }
    Ok(v)
}

fn exec_resize(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let x = req(ins, 0, op, ctx.name)?;
    if opt(ins, 3).is_some() {
        return Err(Error::unsupported("Resize with explicit sizes"));
    }
    let scales_t = opt(ins, 2).or_else(|| opt(ins, 1));
    let scales_t = scales_t
        .ok_or_else(|| Error::inference(format!("Resize `{}`: missing scales", ctx.name)))?;
    let scales = scales_t.as_f32()?;
    let attr = opspec::resize_attr(ctx.attrs);
    Ok(vec![ctx.backend.resize(x, scales, &attr)?])
}
