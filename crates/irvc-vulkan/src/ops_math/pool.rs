//! Pooling and resize kernels.

use irvc_backend::{DevTensor, PoolAttr, ResizeAttr};
use irvc_core::{Error, Result, strides};

use super::MAX_RANK;
use crate::Shader;
use crate::batch::{Launch, grid1, one};
use crate::vk::VkCtx;

pub(crate) fn average_pool_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    attr: &PoolAttr,
) -> Result<DevTensor> {
    if x.shape.len() != 4 {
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
    let out_shape = vec![n, c, oh, ow];
    let outs = ctx.launch(&Launch {
        shader: Shader::AvgPool,
        groups: grid1(total)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

fn resize_validate(attr: &ResizeAttr, rank: usize, scales_len: usize) -> Result<()> {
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
    if rank > MAX_RANK {
        return Err(Error::unsupported("vulkan Resize rank > 6"));
    }
    if scales_len != rank {
        return Err(Error::shape(format!(
            "resize scales len {scales_len} != rank {rank}"
        )));
    }
    Ok(())
}

fn resize_params(x: &DevTensor, out_shape: &[usize], scales: &[f32]) -> Vec<u32> {
    let total: usize = out_shape.iter().product();
    let in_strides = strides(&x.shape);
    let mut params = vec![total as u32, x.shape.len() as u32];
    for d in 0..MAX_RANK {
        params.push(x.shape.get(d).copied().unwrap_or(1) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(in_strides.get(d).copied().unwrap_or(0) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(out_shape.get(d).copied().unwrap_or(1) as u32);
    }
    for d in 0..MAX_RANK {
        params.push(scales.get(d).unwrap_or(&1.0).to_bits());
    }
    params
}

pub(crate) fn resize_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    scales: &[f32],
    attr: &ResizeAttr,
) -> Result<DevTensor> {
    resize_validate(attr, x.shape.len(), scales.len())?;
    let out_shape: Vec<usize> = x
        .shape
        .iter()
        .zip(scales)
        .map(|(&d, &s)| (d as f32 * s).floor() as usize)
        .collect();
    let total: usize = out_shape.iter().product();
    let params = resize_params(x, &out_shape, scales);
    let outs = ctx.launch(&Launch {
        shader: Shader::Resize,
        groups: grid1(total)?,
        ins: [Some(x), None, None, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}
