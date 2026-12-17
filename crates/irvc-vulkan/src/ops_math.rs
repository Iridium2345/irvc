//! Vulkan kernels for elementwise, reduction, norm, pooling and resize ops.
//!
//! Parameter-packing loops index several parallel shape/stride arrays with the
//! same dimension counter; explicit indices stay clearer than synchronized iterators.
#![allow(clippy::needless_range_loop)]

use irvc_backend::{BinaryOp, LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp};
use irvc_core::{Error, Result, Tensor, broadcast_shape, broadcast_strides, strides};

use crate::{Shader, VulkanBackend};

const MAX_RANK: usize = 6;

pub(crate) fn unary_op(backend: &VulkanBackend, op: UnaryOp, x: &Tensor) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let (code, alpha): (u32, f32) = match op {
        UnaryOp::Neg => (0, 0.0),
        UnaryOp::Exp => (1, 0.0),
        UnaryOp::Sqrt => (2, 0.0),
        UnaryOp::Erf => (3, 0.0),
        UnaryOp::Tanh => (4, 0.0),
        UnaryOp::Sigmoid => (5, 0.0),
        UnaryOp::Relu => (6, 0.0),
        UnaryOp::LeakyRelu(a) => (7, a),
        UnaryOp::Sin => (8, 0.0),
    };
    let n = xv.len();
    let params = [n as u32, code, alpha.to_bits()];
    let out = backend.dispatch1(
        Shader::Unary,
        n as u64,
        [Some(xv), None, None, None],
        &params,
        n,
    )?;
    Tensor::new_f32(x.shape.clone(), out)
}

pub(crate) fn binary_op(
    backend: &VulkanBackend,
    op: BinaryOp,
    a: &Tensor,
    b: &Tensor,
) -> Result<Tensor> {
    let av = a.as_f32()?;
    let bv = b.as_f32()?;
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let rank = out_shape.len();
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan binary rank > 6"));
    }
    let sa = broadcast_strides(&a.shape, &out_shape)?;
    let sb = broadcast_strides(&b.shape, &out_shape)?;
    let code: u32 = match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Pow => 4,
        BinaryOp::Mod => 5,
    };
    let n: usize = out_shape.iter().product();
    let mut params = vec![n as u32, code, rank as u32];
    for d in 0..MAX_RANK {
        params.push(if d < rank { out_shape[d] as u32 } else { 1 });
    }
    for d in 0..MAX_RANK {
        params.push(if d < rank { sa[d] as u32 } else { 0 });
    }
    for d in 0..MAX_RANK {
        params.push(if d < rank { sb[d] as u32 } else { 0 });
    }
    let out = backend.dispatch1(
        Shader::Binary,
        n as u64,
        [Some(av), Some(bv), None, None],
        &params,
        n,
    )?;
    Tensor::new_f32(out_shape, out)
}

pub(crate) fn reduce_op(
    backend: &VulkanBackend,
    op: ReduceOp,
    x: &Tensor,
    axes: &[usize],
    keepdims: bool,
) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let rank = x.rank();
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan reduce rank > 6"));
    }
    let mut is_red = vec![false; rank];
    if axes.is_empty() {
        for r in is_red.iter_mut() {
            *r = true;
        }
    } else {
        for &a in axes {
            if a >= rank {
                return Err(Error::shape(format!("reduce axis {a} out of range {rank}")));
            }
            is_red[a] = true;
        }
    }
    let mut kept_shape = Vec::new();
    let mut keep_shape = Vec::new();
    let mut rcount = 1usize;
    for d in 0..rank {
        if is_red[d] {
            rcount = rcount
                .checked_mul(x.shape[d])
                .ok_or_else(|| Error::shape("reduce count overflow"))?;
            if keepdims {
                keep_shape.push(1);
            }
        } else {
            kept_shape.push(x.shape[d]);
            keep_shape.push(x.shape[d]);
        }
    }
    let out_shape = if keepdims { keep_shape } else { kept_shape };
    let out_n: usize = out_shape.iter().product();
    let in_strides = strides(&x.shape);
    let code = if op == ReduceOp::Mean { 0u32 } else { 1u32 };
    let mut params = vec![out_n as u32, code, rank as u32];
    for d in 0..MAX_RANK {
        params.push(if d < rank { x.shape[d] as u32 } else { 1 });
    }
    for d in 0..MAX_RANK {
        params.push(if d < rank { in_strides[d] as u32 } else { 0 });
    }
    for d in 0..MAX_RANK {
        params.push(u32::from(d < rank && is_red[d]));
    }
    params.push(rcount.max(1) as u32);
    let out = backend.dispatch1(
        Shader::Reduce,
        out_n as u64,
        [Some(xv), None, None, None],
        &params,
        out_n,
    )?;
    Tensor::new_f32(out_shape, out)
}

pub(crate) fn layer_norm_op(
    backend: &VulkanBackend,
    x: &Tensor,
    scale: &Tensor,
    bias: &Tensor,
    attr: &LayerNormAttr,
) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let sv = scale.as_f32()?;
    let bv = bias.as_f32()?;
    let rank = x.rank();
    if rank == 0 {
        return Err(Error::shape("layer_norm on scalar"));
    }
    let ax = if attr.axis < 0 {
        attr.axis + rank as i64
    } else {
        attr.axis
    };
    if ax < 0 || ax >= rank as i64 {
        return Err(Error::shape(format!(
            "layer_norm axis {} out of range {rank}",
            attr.axis
        )));
    }
    let ax = ax as usize;
    let tail: usize = x.shape[ax..].iter().product();
    let rows = xv.len() / tail.max(1);
    if sv.len() != tail || bv.len() != tail {
        return Err(Error::shape(format!(
            "layer_norm scale/bias len {}/{} != tail {tail}",
            sv.len(),
            bv.len()
        )));
    }
    let params = [rows as u32, tail as u32, attr.eps.to_bits()];
    let out = backend.dispatch1(
        Shader::LayerNorm,
        rows as u64,
        [Some(xv), Some(sv), Some(bv), None],
        &params,
        xv.len(),
    )?;
    Tensor::new_f32(x.shape.clone(), out)
}

pub(crate) fn softmax_op(backend: &VulkanBackend, x: &Tensor, axis: i64) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let rank = x.rank();
    let ax = if axis < 0 { axis + rank as i64 } else { axis };
    if ax < 0 || ax >= rank as i64 {
        return Err(Error::shape(format!(
            "softmax axis {axis} out of range {rank}"
        )));
    }
    let ax = ax as usize;
    let outer: usize = x.shape[..ax].iter().product();
    let dim = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    let total = outer * inner;
    let params = [outer as u32, dim as u32, inner as u32];
    let out = backend.dispatch1(
        Shader::Softmax,
        total as u64,
        [Some(xv), None, None, None],
        &params,
        xv.len(),
    )?;
    Tensor::new_f32(x.shape.clone(), out)
}

pub(crate) fn instance_norm_op(
    backend: &VulkanBackend,
    x: &Tensor,
    scale: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let sv = scale.as_f32()?;
    let bv = bias.as_f32()?;
    if x.rank() < 2 {
        return Err(Error::shape("instance_norm requires rank >= 2"));
    }
    let c = x.shape[1];
    let sp: usize = x.shape[2..].iter().product();
    if sv.len() != c || bv.len() != c {
        return Err(Error::shape(format!(
            "instance_norm scale/bias len {}/{} != channels {c}",
            sv.len(),
            bv.len()
        )));
    }
    let rows = x.shape[0] * c;
    let params = [rows as u32, sp as u32, c as u32, eps.to_bits()];
    let out = backend.dispatch1(
        Shader::InstanceNorm,
        rows as u64,
        [Some(xv), Some(sv), Some(bv), None],
        &params,
        xv.len(),
    )?;
    Tensor::new_f32(x.shape.clone(), out)
}

pub(crate) fn average_pool_op(
    backend: &VulkanBackend,
    x: &Tensor,
    attr: &PoolAttr,
) -> Result<Tensor> {
    if x.rank() != 4 {
        return Err(Error::unsupported("vulkan AveragePool rank != 4"));
    }
    if attr.kernel_shape.len() < 2 || attr.strides.len() < 2 || attr.pads.len() < 4 {
        return Err(Error::params("AveragePool attrs incomplete"));
    }
    let (n, c, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (kh, kw) = (attr.kernel_shape[0], attr.kernel_shape[1]);
    let (sh, sw) = (attr.strides[0], attr.strides[1]);
    let (pt, pl, pb, pr) = (attr.pads[0], attr.pads[1], attr.pads[2], attr.pads[3]);
    let oh = (h + pt + pb - kh) / sh + 1;
    let ow = (wd + pl + pr - kw) / sw + 1;
    let total = n * c * oh * ow;
    let xv = x.as_f32()?;
    let params = [
        total as u32,
        c as u32,
        h as u32,
        wd as u32,
        kh as u32,
        kw as u32,
        sh as u32,
        sw as u32,
        pt as u32,
        pl as u32,
        oh as u32,
        ow as u32,
    ];
    let out = backend.dispatch1(
        Shader::AvgPool,
        total as u64,
        [Some(xv), None, None, None],
        &params,
        total,
    )?;
    Tensor::new_f32(vec![n, c, oh, ow], out)
}

pub(crate) fn resize_op(
    backend: &VulkanBackend,
    x: &Tensor,
    scales: &[f32],
    attr: &ResizeAttr,
) -> Result<Tensor> {
    if attr.mode != "nearest" {
        return Err(Error::unsupported(&format!("Resize mode {}", attr.mode)));
    }
    if attr.coordinate_transformation_mode != "asymmetric" {
        return Err(Error::unsupported(&format!(
            "Resize coordinate_transformation_mode {}",
            attr.coordinate_transformation_mode
        )));
    }
    if attr.nearest_mode != "floor" {
        return Err(Error::unsupported(&format!(
            "Resize nearest_mode {}",
            attr.nearest_mode
        )));
    }
    let rank = x.rank();
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan Resize rank > 6"));
    }
    if scales.len() != rank {
        return Err(Error::shape(format!(
            "resize scales len {} != rank {rank}",
            scales.len()
        )));
    }
    let out_shape: Vec<usize> = x
        .shape
        .iter()
        .zip(scales)
        .map(|(&d, &s)| (d as f32 * s).floor() as usize)
        .collect();
    let total: usize = out_shape.iter().product();
    let in_strides = strides(&x.shape);
    let mut params = vec![total as u32, rank as u32];
    for d in 0..MAX_RANK {
        params.push(if d < rank { x.shape[d] as u32 } else { 1 });
    }
    for d in 0..MAX_RANK {
        params.push(if d < rank { in_strides[d] as u32 } else { 0 });
    }
    for d in 0..MAX_RANK {
        params.push(if d < rank { out_shape[d] as u32 } else { 1 });
    }
    for d in 0..MAX_RANK {
        params.push(if d < rank {
            scales[d].to_bits()
        } else {
            1.0f32.to_bits()
        });
    }
    let xv = x.as_f32()?;
    let out = backend.dispatch1(
        Shader::Resize,
        total as u64,
        [Some(xv), None, None, None],
        &params,
        total,
    )?;
    Tensor::new_f32(out_shape, out)
}
