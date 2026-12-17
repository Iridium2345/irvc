//! Node execution dispatch: host ops, backend kernels and random ops.

use irvc_backend::{
    Backend, BinaryOp, ConvAttr, ConvTransposeAttr, GemmAttr, GruAttr, LayerNormAttr, PoolAttr,
    ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{DType, Error, Result, Tensor};

use crate::attrs::AttrMap;
use crate::host_ops;
use crate::host_tensor::{self, CmpOp};
use crate::rng::Rng;

fn req<'a>(ins: &[Option<&'a Tensor>], i: usize, op: &str, name: &str) -> Result<&'a Tensor> {
    match ins.get(i) {
        Some(Some(t)) => Ok(*t),
        _ => Err(Error::inference(format!(
            "{op} `{name}`: missing input {i}"
        ))),
    }
}

fn opt<'a>(ins: &[Option<&'a Tensor>], i: usize) -> Option<&'a Tensor> {
    match ins.get(i) {
        Some(Some(t)) => Some(*t),
        _ => None,
    }
}

fn ints_arg(ins: &[Option<&Tensor>], i: usize) -> Result<Option<Vec<i64>>> {
    match opt(ins, i) {
        Some(t) => Ok(Some(t.to_i64_vec()?)),
        None => Ok(None),
    }
}

fn usizes(v: &[i64]) -> Result<Vec<usize>> {
    v.iter()
        .map(|&x| usize::try_from(x).map_err(|_| Error::shape(format!("negative dim {x}"))))
        .collect()
}

fn const_tensor(attrs: &AttrMap) -> Result<Option<Tensor>> {
    match attrs.tensor("value") {
        Some(tp) => Ok(Some(tp.to_tensor()?)),
        None => Ok(None),
    }
}

fn binary_from_name(op: &str) -> Option<BinaryOp> {
    match op {
        "Add" => Some(BinaryOp::Add),
        "Sub" => Some(BinaryOp::Sub),
        "Mul" => Some(BinaryOp::Mul),
        "Div" => Some(BinaryOp::Div),
        "Pow" => Some(BinaryOp::Pow),
        "Mod" => Some(BinaryOp::Mod),
        _ => None,
    }
}

fn unary_from_name(op: &str) -> Option<UnaryOp> {
    match op {
        "Neg" => Some(UnaryOp::Neg),
        "Exp" => Some(UnaryOp::Exp),
        "Sqrt" => Some(UnaryOp::Sqrt),
        "Erf" => Some(UnaryOp::Erf),
        "Tanh" => Some(UnaryOp::Tanh),
        "Sigmoid" => Some(UnaryOp::Sigmoid),
        "Relu" => Some(UnaryOp::Relu),
        "Sin" => Some(UnaryOp::Sin),
        _ => None,
    }
}

pub struct ExecCtx<'a> {
    pub op_type: &'a str,
    pub name: &'a str,
    pub attrs: &'a AttrMap,
    pub n_outputs: usize,
    pub backend: &'a dyn Backend,
}

pub fn exec_node(
    ctx: &ExecCtx<'_>,
    ins: &[Option<&Tensor>],
    ins_names: &[String],
    rng: &mut Rng,
) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    if let Some(u) = unary_from_name(op) {
        return Ok(vec![ctx.backend.unary(u, req(ins, 0, op, name)?)?]);
    }
    if let Some(b) = binary_from_name(op) {
        let a = req(ins, 0, op, name)?;
        let c = req(ins, 1, op, name)?;
        if a.dtype() == DType::F32 && c.dtype() == DType::F32 {
            return Ok(vec![ctx.backend.binary(b, a, c)?]);
        }
        return Ok(vec![host_tensor::int_binary(op, a, c)?]);
    }
    exec_edge(ctx, ins, ins_names, rng)
}

fn exec_edge(
    ctx: &ExecCtx<'_>,
    ins: &[Option<&Tensor>],
    ins_names: &[String],
    rng: &mut Rng,
) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let name = ctx.name;
    let attrs = ctx.attrs;
    let backend = ctx.backend;
    match op {
        "Constant" => {
            let t = const_tensor(attrs)?.ok_or_else(|| {
                Error::inference(format!("Constant `{name}`: missing value tensor"))
            })?;
            Ok(vec![t])
        }
        "Identity" => Ok(vec![req(ins, 0, op, name)?.clone()]),
        "Shape" => {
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
        "Reshape" => {
            let x = req(ins, 0, op, name)?;
            let sh = req(ins, 1, op, name)?;
            let allowzero = attrs.int_or("allowzero", 0) != 0;
            Ok(vec![host_ops::reshape(x, &sh.to_i64_vec()?, allowzero)?])
        }
        "Transpose" => {
            let x = req(ins, 0, op, name)?;
            Ok(vec![host_ops::transpose(x, attrs.ints("perm").as_deref())?])
        }
        "Unsqueeze" => {
            let x = req(ins, 0, op, name)?;
            let axes = match ints_arg(ins, 1)? {
                Some(v) => v,
                None => attrs.required_ints("axes", op)?,
            };
            Ok(vec![host_ops::unsqueeze(x, &axes)?])
        }
        "Squeeze" => {
            let x = req(ins, 0, op, name)?;
            let axes = match ints_arg(ins, 1)? {
                Some(v) => Some(v),
                None => attrs.ints("axes"),
            };
            Ok(vec![host_ops::squeeze(x, axes.as_deref())?])
        }
        "Slice" => {
            let x = req(ins, 0, op, name)?;
            let starts = ints_arg(ins, 1)?
                .ok_or_else(|| Error::inference(format!("Slice `{name}`: missing starts")))?;
            let ends = ints_arg(ins, 2)?
                .ok_or_else(|| Error::inference(format!("Slice `{name}`: missing ends")))?;
            let axes = ints_arg(ins, 3)?.unwrap_or_default();
            let steps = ints_arg(ins, 4)?.unwrap_or_default();
            Ok(vec![host_ops::slice(x, &starts, &ends, &axes, &steps)?])
        }
        "Gather" => {
            let d = req(ins, 0, op, name)?;
            let idx = req(ins, 1, op, name)?;
            Ok(vec![host_ops::gather(d, idx, attrs.int_or("axis", 0))?])
        }
        "Concat" => {
            let mut ts = Vec::with_capacity(ins.len());
            for (i, t) in ins.iter().enumerate() {
                ts.push(t.ok_or_else(|| {
                    Error::inference(format!("Concat `{name}`: missing input {i}"))
                })?);
            }
            Ok(vec![host_ops::concat(&ts, attrs.int_or("axis", 0))?])
        }
        "Split" => {
            let x = req(ins, 0, op, name)?;
            let axis = attrs.int_or("axis", 0);
            let sizes = match ints_arg(ins, 1)? {
                Some(v) => Some(usizes(&v)?),
                None => match attrs.ints("split") {
                    Some(v) => Some(usizes(&v)?),
                    None => None,
                },
            };
            Ok(host_ops::split(x, axis, sizes.as_deref(), ctx.n_outputs)?)
        }
        "Expand" => {
            let x = req(ins, 0, op, name)?;
            let sh = req(ins, 1, op, name)?;
            Ok(vec![host_ops::expand(x, &sh.to_i64_vec()?)?])
        }
        "Pad" => {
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
        "Cast" => {
            let x = req(ins, 0, op, name)?;
            let to = attrs
                .int("to")
                .ok_or_else(|| Error::inference(format!("Cast `{name}`: missing `to`")))?;
            Ok(vec![host_tensor::cast(x, to)?])
        }
        "Range" => Ok(vec![host_tensor::range(
            req(ins, 0, op, name)?,
            req(ins, 1, op, name)?,
            req(ins, 2, op, name)?,
        )?]),
        "Where" => Ok(vec![host_tensor::where_sel(
            req(ins, 0, op, name)?,
            req(ins, 1, op, name)?,
            req(ins, 2, op, name)?,
        )?]),
        "Equal" => Ok(vec![host_tensor::compare(
            CmpOp::Equal,
            req(ins, 0, op, name)?,
            req(ins, 1, op, name)?,
        )?]),
        "Less" => Ok(vec![host_tensor::compare(
            CmpOp::Less,
            req(ins, 0, op, name)?,
            req(ins, 1, op, name)?,
        )?]),
        "Greater" => Ok(vec![host_tensor::compare(
            CmpOp::Greater,
            req(ins, 0, op, name)?,
            req(ins, 1, op, name)?,
        )?]),
        "ConstantOfShape" => {
            let sh = req(ins, 0, op, name)?;
            let v = const_tensor(attrs)?;
            Ok(vec![host_ops::constant_of_shape(sh, v.as_ref())?])
        }
        "CumSum" => {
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
        "ScatterND" => Ok(vec![host_tensor::scatter_nd(
            req(ins, 0, op, name)?,
            req(ins, 1, op, name)?,
            req(ins, 2, op, name)?,
        )?]),
        "RandomUniform" => {
            let shape = usizes(&attrs.required_ints("shape", op)?)?;
            if attrs.int_or("dtype", 1) != 1 {
                return Err(Error::unsupported("RandomUniform non-f32 dtype"));
            }
            let low = attrs.float_or("low", 0.0);
            let high = attrs.float_or("high", 1.0);
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|_| low + (high - low) * rng.uniform_f32())
                .collect();
            Ok(vec![Tensor::new_f32(shape, data)?])
        }
        "RandomNormalLike" => {
            let x = req(ins, 0, op, name)?;
            let mean = attrs.float_or("mean", 0.0);
            let scale = attrs.float_or("scale", 1.0);
            let data: Vec<f32> = (0..x.numel())
                .map(|_| mean + scale * rng.normal_f32())
                .collect();
            Ok(vec![Tensor::new_f32(x.shape.clone(), data)?])
        }
        "LeakyRelu" => Ok(vec![backend.unary(
            UnaryOp::LeakyRelu(attrs.float_or("alpha", 0.01)),
            req(ins, 0, op, name)?,
        )?]),
        "ReduceMean" | "ReduceSum" => exec_reduce(ctx, ins),
        "Softmax" => {
            Ok(vec![backend.softmax(
                req(ins, 0, op, name)?,
                attrs.int_or("axis", -1),
            )?])
        }
        "LayerNormalization" => exec_layer_norm(ctx, ins),
        "InstanceNormalization" => {
            let eps = attrs.float_or("epsilon", 1e-5);
            Ok(vec![backend.instance_norm(
                req(ins, 0, op, name)?,
                req(ins, 1, op, name)?,
                req(ins, 2, op, name)?,
                eps,
            )?])
        }
        "Conv" => exec_conv(ctx, ins),
        "ConvTranspose" => exec_conv_transpose(ctx, ins),
        "MatMul" => Ok(vec![
            backend.matmul(req(ins, 0, op, name)?, req(ins, 1, op, name)?)?,
        ]),
        "Gemm" => {
            let attr = GemmAttr {
                alpha: attrs.float_or("alpha", 1.0),
                beta: attrs.float_or("beta", 1.0),
                trans_a: attrs.int_or("transA", 0) != 0,
                trans_b: attrs.int_or("transB", 0) != 0,
            };
            Ok(vec![backend.gemm(
                req(ins, 0, op, name)?,
                req(ins, 1, op, name)?,
                opt(ins, 2),
                &attr,
            )?])
        }
        "AveragePool" => {
            let x = req(ins, 0, op, name)?;
            let spatial = x.rank() - 2;
            let kernel_shape = usizes(&attrs.required_ints("kernel_shape", op)?)?;
            let strides = attrs
                .ints("strides")
                .map(|v| usizes(&v))
                .transpose()?
                .unwrap_or_else(|| vec![1; spatial]);
            let pads = attrs
                .ints("pads")
                .map(|v| usizes(&v))
                .transpose()?
                .unwrap_or_else(|| vec![0; 2 * spatial]);
            Ok(vec![backend.average_pool(
                x,
                &PoolAttr {
                    kernel_shape,
                    strides,
                    pads,
                },
            )?])
        }
        "GRU" => exec_gru(ctx, ins, ins_names),
        "Resize" => exec_resize(ctx, ins),
        "BatchNormalization" => {
            let eps = attrs.float_or("epsilon", 1e-5);
            Ok(vec![host_ops::batch_norm(
                req(ins, 0, op, name)?,
                req(ins, 1, op, name)?,
                req(ins, 2, op, name)?,
                req(ins, 3, op, name)?,
                req(ins, 4, op, name)?,
                eps,
            )?])
        }
        other => Err(Error::unsupported(other)),
    }
}

fn exec_reduce(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let op = ctx.op_type;
    let x = req(ins, 0, op, ctx.name)?;
    let axes = match ints_arg(ins, 1)? {
        Some(v) => Some(v),
        None => ctx.attrs.ints("axes"),
    };
    let keepdims = ctx.attrs.int_or("keepdims", 1) != 0;
    let noop = ctx.attrs.int_or("noop_with_empty_axes", 0) != 0;
    let rank = x.rank();
    let axes: Vec<usize> = match axes {
        Some(v) if !v.is_empty() => {
            let mut a: Vec<usize> = v
                .iter()
                .map(|&ax| host_ops::norm_axis(ax, rank))
                .collect::<Result<_>>()?;
            a.sort_unstable();
            a.dedup();
            a
        }
        _ => {
            if noop {
                return Ok(vec![x.clone()]);
            }
            (0..rank).collect()
        }
    };
    let rop = if op == "ReduceMean" {
        ReduceOp::Mean
    } else {
        ReduceOp::Sum
    };
    Ok(vec![ctx.backend.reduce(rop, x, &axes, keepdims)?])
}

fn exec_layer_norm(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let attr = LayerNormAttr {
        axis: ctx.attrs.int_or("axis", -1),
        eps: ctx.attrs.float_or("epsilon", 1e-5),
    };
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
    let spatial = x.rank() - 2;
    let kernel_shape = match ctx.attrs.ints("kernel_shape") {
        Some(v) => usizes(&v)?,
        None => w.shape[2..].to_vec(),
    };
    let strides = ctx
        .attrs
        .ints("strides")
        .map(|v| usizes(&v))
        .transpose()?
        .unwrap_or_else(|| vec![1; spatial]);
    let pads = ctx
        .attrs
        .ints("pads")
        .map(|v| usizes(&v))
        .transpose()?
        .unwrap_or_else(|| vec![0; 2 * spatial]);
    let dilations = ctx
        .attrs
        .ints("dilations")
        .map(|v| usizes(&v))
        .transpose()?
        .unwrap_or_else(|| vec![1; spatial]);
    let group = ctx.attrs.int_or("group", 1) as usize;
    let attr = ConvAttr {
        kernel_shape,
        strides,
        pads,
        dilations,
        group,
    };
    Ok(vec![ctx.backend.conv(x, w, b, &attr)?])
}

fn exec_conv_transpose(ctx: &ExecCtx<'_>, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = req(ins, 0, ctx.op_type, ctx.name)?;
    let w = req(ins, 1, ctx.op_type, ctx.name)?;
    let b = opt(ins, 2);
    let spatial = x.rank() - 2;
    let kernel_shape = match ctx.attrs.ints("kernel_shape") {
        Some(v) => usizes(&v)?,
        None => w.shape[2..].to_vec(),
    };
    let strides = ctx
        .attrs
        .ints("strides")
        .map(|v| usizes(&v))
        .transpose()?
        .unwrap_or_else(|| vec![1; spatial]);
    let pads = ctx
        .attrs
        .ints("pads")
        .map(|v| usizes(&v))
        .transpose()?
        .unwrap_or_else(|| vec![0; 2 * spatial]);
    let dilations = ctx
        .attrs
        .ints("dilations")
        .map(|v| usizes(&v))
        .transpose()?
        .unwrap_or_else(|| vec![1; spatial]);
    let output_padding = ctx
        .attrs
        .ints("output_padding")
        .map(|v| usizes(&v))
        .transpose()?
        .unwrap_or_else(|| vec![0; spatial]);
    let group = ctx.attrs.int_or("group", 1) as usize;
    let attr = ConvTransposeAttr {
        kernel_shape,
        strides,
        pads,
        dilations,
        group,
        output_padding,
    };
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
    let attr = GruAttr {
        hidden_size: ctx
            .attrs
            .int("hidden_size")
            .ok_or_else(|| Error::inference("GRU: missing hidden_size"))?
            as usize,
        direction: ctx
            .attrs
            .string("direction")
            .unwrap_or_else(|| "forward".into()),
        linear_before_reset: ctx.attrs.int_or("linear_before_reset", 0) != 0,
        layout: ctx.attrs.int_or("layout", 0) as usize,
    };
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
    let attr = ResizeAttr {
        mode: ctx.attrs.string("mode").unwrap_or_else(|| "nearest".into()),
        coordinate_transformation_mode: ctx
            .attrs
            .string("coordinate_transformation_mode")
            .unwrap_or_else(|| "half_pixel".into()),
        nearest_mode: ctx
            .attrs
            .string("nearest_mode")
            .unwrap_or_else(|| "round_prefer_floor".into()),
    };
    Ok(vec![ctx.backend.resize(x, scales, &attr)?])
}
