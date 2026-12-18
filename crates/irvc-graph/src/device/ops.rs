use irvc_backend::DevTensor;
use irvc_core::{Error, Result};

use super::{DevCtx, Src};
use crate::exec::ExecCtx;
use crate::opspec;

pub(super) fn exec_kernel_edge(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    match op {
        "ReduceMean" | "ReduceSum" => dev_reduce(ctx, dc, srcs),
        "Softmax" => dev_softmax(ctx, dc, srcs),
        "LayerNormalization" => dev_layer_norm(ctx, dc, srcs),
        "InstanceNormalization" => dev_instance_norm(ctx, dc, srcs),
        "Conv" => dev_conv(ctx, dc, srcs),
        "ConvTranspose" => dev_conv_transpose(ctx, dc, srcs),
        "MatMul" => dev_matmul(ctx, dc, srcs),
        "Gemm" => dev_gemm(ctx, dc, srcs),
        "AveragePool" => dev_average_pool(ctx, dc, srcs),
        "Resize" => dev_resize(ctx, dc, srcs),
        "GRU" => exec_gru(ctx, dc, srcs),
        "Equal" | "Less" | "Greater" | "Where" | "CumSum" => {
            super::select::exec_kernel(ctx, dc, srcs)
        }
        other => Err(Error::unsupported(other)),
    }
}

fn dev_reduce(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let dev = dc.dev;
    let x = dc.req(srcs, 0, op, name)?;
    let axes_in = match srcs.get(1) {
        Some(Some(s)) => match s.host() {
            Some(t) => Some(t.to_i64_vec()?),
            None => {
                return Err(Error::inference(format!(
                    "{op} `{name}`: axes input must be host-resident"
                )));
            }
        },
        _ => None,
    };
    let Some((rop, axes)) = opspec::reduce_plan(ctx.attrs, op, x.shape.len(), axes_in)? else {
        return Ok(vec![dev.view(x, x.shape.clone())?]);
    };
    let keepdims = ctx.attrs.int_or("keepdims", 1) != 0;
    Ok(vec![dev.reduce(rop, x, &axes, keepdims)?])
}

fn dev_softmax(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let x = dc.req(srcs, 0, op, ctx.name)?;
    Ok(vec![dc.dev.softmax(x, ctx.attrs.int_or("axis", -1))?])
}

fn dev_layer_norm(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let x = dc.req(srcs, 0, op, name)?;
    let scale = dc.req(srcs, 1, op, name)?;
    let bias = dc.req(srcs, 2, op, name)?;
    let attr = opspec::layer_norm_attr(ctx.attrs);
    Ok(vec![dc.dev.layer_norm(x, scale, bias, &attr)?])
}

fn dev_instance_norm(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let x = dc.req(srcs, 0, op, name)?;
    let scale = dc.req(srcs, 1, op, name)?;
    let bias = dc.req(srcs, 2, op, name)?;
    let eps = ctx.attrs.float_or("epsilon", 1e-5);
    Ok(vec![dc.dev.instance_norm(x, scale, bias, eps)?])
}

fn dev_conv(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let x = dc.req(srcs, 0, op, name)?;
    let w = dc.req(srcs, 1, op, name)?;
    let b = opt_dev(dc, srcs, 2)?;
    let attr = opspec::conv_attr(ctx.attrs, x.shape.len(), &w.shape, ctx.epilogue)?;
    Ok(vec![dc.dev.conv(x, w, b, &attr)?])
}

fn dev_conv_transpose(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let x = dc.req(srcs, 0, op, name)?;
    let w = dc.req(srcs, 1, op, name)?;
    let b = opt_dev(dc, srcs, 2)?;
    let attr = opspec::conv_transpose_attr(ctx.attrs, x.shape.len(), &w.shape)?;
    Ok(vec![dc.dev.conv_transpose(x, w, b, &attr)?])
}

fn dev_matmul(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let a = dc.req(srcs, 0, op, ctx.name)?;
    let b = dc.req(srcs, 1, op, ctx.name)?;
    Ok(vec![dc.dev.matmul(a, b)?])
}

fn dev_gemm(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let a = dc.req(srcs, 0, op, name)?;
    let b = dc.req(srcs, 1, op, name)?;
    let c = opt_dev(dc, srcs, 2)?;
    let attr = opspec::gemm_attr(ctx.attrs);
    Ok(vec![dc.dev.gemm(a, b, c, &attr)?])
}

fn dev_average_pool(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let x = dc.req(srcs, 0, op, name)?;
    let attr = opspec::pool_attr(ctx.attrs, op, x.shape.len())?;
    Ok(vec![dc.dev.average_pool(x, &attr)?])
}

fn dev_resize(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let x = dc.req(srcs, 0, op, name)?;
    let scales_t = srcs
        .get(2)
        .and_then(|s| s.as_ref().and_then(|v| v.host()))
        .or_else(|| srcs.get(1).and_then(|s| s.as_ref().and_then(|v| v.host())))
        .ok_or_else(|| Error::inference(format!("Resize `{name}`: missing host scales")))?;
    let scales = scales_t.as_f32()?;
    let attr = opspec::resize_attr(ctx.attrs);
    Ok(vec![dc.dev.resize(x, scales, &attr)?])
}

fn opt_dev<'b>(
    dc: &'b DevCtx<'_>,
    srcs: &'b [Option<Src<'_>>],
    i: usize,
) -> Result<Option<&'b DevTensor>> {
    match srcs.get(i) {
        Some(Some(_)) => Ok(Some(dc.req(srcs, i, "", "")?)),
        _ => Ok(None),
    }
}

fn exec_gru(
    ctx: &ExecCtx<'_>,
    dc: &DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
) -> Result<Vec<DevTensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    if matches!(srcs.get(4), Some(Some(_))) {
        return Err(Error::unsupported("GRU sequence_lens"));
    }
    if let Some(Some(src)) = srcs.get(5) {
        let h0 = match src.host() {
            Some(t) => t.as_f32()?,
            None => return Err(Error::unsupported("GRU device initial_h")),
        };
        if h0.iter().any(|&v| v != 0.0) {
            return Err(Error::unsupported("GRU nonzero initial_h"));
        }
    }
    let x = dc.req(srcs, 0, op, name)?;
    let w = dc.req(srcs, 1, op, name)?;
    let r = dc.req(srcs, 2, op, name)?;
    let b = dc.req(srcs, 3, op, name)?;
    let attr = opspec::gru_attr(ctx.attrs)?;
    let out = dc.dev.gru(x, w, r, b, &attr)?;
    if ctx.n_outputs > 1 {
        Ok(vec![out.y, out.y_h])
    } else {
        dc.dev.release(out.y_h);
        Ok(vec![out.y])
    }
}
