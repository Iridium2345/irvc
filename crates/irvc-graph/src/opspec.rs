//! Node attribute parsing shared by host and device-resident execution.
//!
//! Each function reads ONNX attributes and the input shapes needed to build the
//! attribute structs the backends consume, so validation rules live in one
//! place for every execution path.

use irvc_backend::{
    BinaryOp, ConvAttr, ConvTransposeAttr, Epilogue, GemmAttr, GruAttr, LayerNormAttr, PoolAttr,
    ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::{Error, Result};

use crate::attrs::AttrMap;

pub(crate) fn usizes(v: &[i64]) -> Result<Vec<usize>> {
    v.iter()
        .map(|&x| usize::try_from(x).map_err(|_| Error::shape(format!("negative dim {x}"))))
        .collect()
}

pub(crate) fn binary_from_name(op: &str) -> Option<BinaryOp> {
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

pub(crate) fn unary_from_name(op: &str) -> Option<UnaryOp> {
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

/// Spatial parameter vector: attribute value or `default` per dimension.
fn spatial_vec(attrs: &AttrMap, name: &str, spatial: usize, default: usize) -> Result<Vec<usize>> {
    match attrs.ints(name) {
        Some(v) => usizes(&v),
        None => Ok(vec![default; spatial]),
    }
}

fn kernel_shape(attrs: &AttrMap, w_shape: &[usize]) -> Result<Vec<usize>> {
    match attrs.ints("kernel_shape") {
        Some(v) => usizes(&v),
        None => Ok(w_shape[2..].to_vec()),
    }
}

pub(crate) fn conv_attr(
    attrs: &AttrMap,
    x_rank: usize,
    w_shape: &[usize],
    epilogue: Epilogue,
) -> Result<ConvAttr> {
    let spatial = x_rank
        .checked_sub(2)
        .ok_or_else(|| Error::shape(format!("Conv expects rank >= 3 input, got rank {x_rank}")))?;
    Ok(ConvAttr {
        kernel_shape: kernel_shape(attrs, w_shape)?,
        strides: spatial_vec(attrs, "strides", spatial, 1)?,
        pads: spatial_vec(attrs, "pads", 2 * spatial, 0)?,
        dilations: spatial_vec(attrs, "dilations", spatial, 1)?,
        group: attrs.int_or("group", 1) as usize,
        epilogue,
    })
}

/// Activation recorded as a conv epilogue: `Relu` or `LeakyRelu` with `alpha`.
pub(crate) fn epilogue_of(op: &str, attrs: &AttrMap) -> Option<Epilogue> {
    match op {
        "Relu" => Some(Epilogue::Relu),
        "LeakyRelu" => Some(Epilogue::LeakyRelu(attrs.float_or("alpha", 0.01))),
        _ => None,
    }
}

pub(crate) fn conv_transpose_attr(
    attrs: &AttrMap,
    x_rank: usize,
    w_shape: &[usize],
) -> Result<ConvTransposeAttr> {
    let spatial = x_rank.checked_sub(2).ok_or_else(|| {
        Error::shape(format!(
            "ConvTranspose expects rank >= 3 input, got rank {x_rank}"
        ))
    })?;
    Ok(ConvTransposeAttr {
        kernel_shape: kernel_shape(attrs, w_shape)?,
        strides: spatial_vec(attrs, "strides", spatial, 1)?,
        pads: spatial_vec(attrs, "pads", 2 * spatial, 0)?,
        dilations: spatial_vec(attrs, "dilations", spatial, 1)?,
        group: attrs.int_or("group", 1) as usize,
        output_padding: spatial_vec(attrs, "output_padding", spatial, 0)?,
    })
}

pub(crate) fn gemm_attr(attrs: &AttrMap) -> GemmAttr {
    GemmAttr {
        alpha: attrs.float_or("alpha", 1.0),
        beta: attrs.float_or("beta", 1.0),
        trans_a: attrs.int_or("transA", 0) != 0,
        trans_b: attrs.int_or("transB", 0) != 0,
    }
}

pub(crate) fn layer_norm_attr(attrs: &AttrMap) -> LayerNormAttr {
    LayerNormAttr {
        axis: attrs.int_or("axis", -1),
        eps: attrs.float_or("epsilon", 1e-5),
    }
}

pub(crate) fn pool_attr(attrs: &AttrMap, op: &str, x_rank: usize) -> Result<PoolAttr> {
    let spatial = x_rank
        .checked_sub(2)
        .ok_or_else(|| Error::shape(format!("{op} expects rank >= 3 input, got rank {x_rank}")))?;
    Ok(PoolAttr {
        kernel_shape: usizes(&attrs.required_ints("kernel_shape", op)?)?,
        strides: spatial_vec(attrs, "strides", spatial, 1)?,
        pads: spatial_vec(attrs, "pads", 2 * spatial, 0)?,
    })
}

pub(crate) fn resize_attr(attrs: &AttrMap) -> ResizeAttr {
    ResizeAttr {
        mode: attrs.string("mode").unwrap_or_else(|| "nearest".into()),
        coordinate_transformation_mode: attrs
            .string("coordinate_transformation_mode")
            .unwrap_or_else(|| "half_pixel".into()),
        nearest_mode: attrs
            .string("nearest_mode")
            .unwrap_or_else(|| "round_prefer_floor".into()),
    }
}

pub(crate) fn gru_attr(attrs: &AttrMap) -> Result<GruAttr> {
    Ok(GruAttr {
        hidden_size: attrs
            .int("hidden_size")
            .ok_or_else(|| Error::inference("GRU: missing hidden_size"))?
            as usize,
        direction: attrs
            .string("direction")
            .unwrap_or_else(|| "forward".into()),
        linear_before_reset: attrs.int_or("linear_before_reset", 0) != 0,
        layout: attrs.int_or("layout", 0) as usize,
    })
}

/// `Shape` op output: dims slice selected by the `start`/`end` attributes.
pub(crate) fn shape_dims(attrs: &AttrMap, shape: &[usize], name: &str) -> Result<Vec<i64>> {
    let _ = name;
    let rank = shape.len() as i64;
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
    Ok(shape[start as usize..end as usize]
        .iter()
        .map(|&d| d as i64)
        .collect())
}

/// Reduction spec: `None` when `noop_with_empty_axes` keeps the input unchanged.
pub(crate) fn reduce_plan(
    attrs: &AttrMap,
    op: &str,
    x_rank: usize,
    axes_in: Option<Vec<i64>>,
) -> Result<Option<(ReduceOp, Vec<usize>)>> {
    let axes = match axes_in {
        Some(v) => Some(v),
        None => attrs.ints("axes"),
    };
    let keepdims = attrs.int_or("keepdims", 1) != 0;
    let noop = attrs.int_or("noop_with_empty_axes", 0) != 0;
    let _ = keepdims;
    let axes: Vec<usize> = match axes {
        Some(v) if !v.is_empty() => {
            let mut a: Vec<usize> = v
                .iter()
                .map(|&ax| crate::host_ops::norm_axis(ax, x_rank))
                .collect::<Result<_>>()?;
            a.sort_unstable();
            a.dedup();
            a
        }
        _ => {
            if noop {
                return Ok(None);
            }
            (0..x_rank).collect()
        }
    };
    let rop = if op == "ReduceMean" {
        ReduceOp::Mean
    } else {
        ReduceOp::Sum
    };
    Ok(Some((rop, axes)))
}
