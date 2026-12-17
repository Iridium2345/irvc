//! Vulkan conv / conv_transpose kernels over device-resident tensors.
//!
//! Both shaders are implicit-GEMM tiled over (output channel, spatial
//! position); the parameter vectors pack the normalized 2-D view used by the
//! shaders (1-D convs set `h = oh = kh = sh = 1`).

mod params;

use irvc_backend::{ConvAttr, ConvTransposeAttr, DevTensor};
use irvc_core::{Error, Result};

use crate::Shader;
use crate::batch::{Launch, one};
use crate::vk::VkCtx;

use params::{conv1d_params, conv2d_params, deconv1d_params, deconv2d_params};

pub(crate) fn conv_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    w: &DevTensor,
    b: Option<&DevTensor>,
    attr: &ConvAttr,
) -> Result<DevTensor> {
    let group = attr.group.max(1);
    let has_bias = u32::from(b.is_some());
    let (params, out_shape, groups) = match x.shape.len() {
        3 => conv1d_params(x, w, attr, group, has_bias)?,
        4 => conv2d_params(x, w, attr, group, has_bias)?,
        r => return Err(Error::unsupported(&format!("vulkan conv rank {r}"))),
    };
    let outs = ctx.launch(&Launch {
        shader: Shader::Conv,
        groups,
        ins: [Some(x), Some(w), b, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}

pub(crate) fn conv_transpose_op(
    ctx: &mut VkCtx,
    x: &DevTensor,
    w: &DevTensor,
    b: Option<&DevTensor>,
    attr: &ConvTransposeAttr,
) -> Result<DevTensor> {
    let group = attr.group.max(1);
    let has_bias = u32::from(b.is_some());
    let (params, out_shape, groups) = match x.shape.len() {
        3 => deconv1d_params(x, w, attr, group, has_bias)?,
        4 => deconv2d_params(x, w, attr, group, has_bias)?,
        r => {
            return Err(Error::unsupported(&format!(
                "vulkan conv_transpose rank {r}"
            )));
        }
    };
    let outs = ctx.launch(&Launch {
        shader: Shader::ConvTranspose,
        groups,
        ins: [Some(x), Some(w), b, None],
        params: &params,
        out_shapes: std::slice::from_ref(&out_shape),
    })?;
    one(outs)
}
