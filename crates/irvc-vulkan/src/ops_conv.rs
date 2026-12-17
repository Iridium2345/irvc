//! Vulkan conv / conv_transpose kernels over device-resident tensors.
//!
//! Both shaders are implicit-GEMM tiled over (output channel, spatial
//! position); the parameter vectors pack the normalized 2-D view used by the
//! shaders (1-D convs set `h = oh = kh = sh = 1`).

use irvc_backend::{ConvAttr, ConvTransposeAttr, DevTensor};
use irvc_core::{Error, Result};

use crate::Shader;
use crate::batch::Launch;
use crate::vk::VkCtx;

fn conv_out_len(
    in_len: usize,
    pad0: usize,
    pad1: usize,
    k: usize,
    stride: usize,
    dil: usize,
) -> Result<usize> {
    if k == 0 || stride == 0 {
        return Err(Error::params("conv kernel/stride must be non-zero"));
    }
    let eff = dil
        .checked_mul(k - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::params("conv dilation overflow"))?;
    let total = in_len + pad0 + pad1;
    if total < eff {
        return Err(Error::shape(format!(
            "conv input {in_len} with pads {pad0}/{pad1} smaller than kernel extent {eff}"
        )));
    }
    Ok((total - eff) / stride + 1)
}

fn deconv_out_len(
    in_len: usize,
    pad0: usize,
    pad1: usize,
    k: usize,
    stride: usize,
    dil: usize,
    out_pad: usize,
) -> Result<usize> {
    if in_len == 0 || k == 0 || stride == 0 {
        return Err(Error::params(
            "conv_transpose empty input or zero kernel/stride",
        ));
    }
    let eff = dil
        .checked_mul(k - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::params("conv_transpose dilation overflow"))?;
    let base = (in_len - 1) * stride + eff + out_pad;
    if base < pad0 + pad1 {
        return Err(Error::shape("conv_transpose output length negative"));
    }
    Ok(base - pad0 - pad1)
}

fn need_pads(pads: &[usize], n: usize) -> Result<()> {
    if pads.len() < n {
        return Err(Error::params(format!(
            "expected {n} pads, got {}",
            pads.len()
        )));
    }
    Ok(())
}

fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

fn one(mut outs: Vec<DevTensor>) -> Result<DevTensor> {
    outs.pop()
        .ok_or_else(|| Error::backend("vulkan dispatch returned no output"))
}

/// Tiled workgroup counts: spatial tiles, channel tiles per group, batch*group.
fn tiled_groups(spatial: usize, cout_g: usize, n: usize, group: usize) -> Result<[u32; 3]> {
    if cout_g == 0 {
        return Err(Error::shape("conv output channels per group is zero"));
    }
    Ok([
        ceil_div(spatial, 64),
        ceil_div(cout_g, 64),
        n.checked_mul(group)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| Error::shape("conv batch*group overflow"))?,
    ])
}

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

fn conv1d_params(
    x: &DevTensor,
    w: &DevTensor,
    attr: &ConvAttr,
    group: usize,
    has_bias: u32,
) -> Result<(Vec<u32>, Vec<usize>, [u32; 3])> {
    let (n, cin, lin) = (x.shape[0], x.shape[1], x.shape[2]);
    let (cout, cin_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
    if cin != cin_g * group || cout % group != 0 {
        return Err(Error::shape(format!(
            "conv1d channel mismatch: cin={cin} w_cin={cin_g} group={group} cout={cout}"
        )));
    }
    if attr.strides.is_empty() || attr.dilations.is_empty() {
        return Err(Error::params("conv1d missing strides/dilations"));
    }
    need_pads(&attr.pads, 2)?;
    let (stride, pad0, pad1, dil) = (
        attr.strides[0],
        attr.pads[0],
        attr.pads[1],
        attr.dilations[0],
    );
    let lout = conv_out_len(lin, pad0, pad1, k, stride, dil)?;
    let params = vec![
        0,
        cin as u32,
        cout as u32,
        1,
        lin as u32,
        1,
        k as u32,
        1,
        stride as u32,
        0,
        pad0 as u32,
        1,
        dil as u32,
        1,
        lout as u32,
        group as u32,
        has_bias,
    ];
    let groups = tiled_groups(lout, cout / group, n, group)?;
    Ok((params, vec![n, cout, lout], groups))
}

fn conv2d_params(
    x: &DevTensor,
    w: &DevTensor,
    attr: &ConvAttr,
    group: usize,
    has_bias: u32,
) -> Result<(Vec<u32>, Vec<usize>, [u32; 3])> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (cout, cin_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    if cin != cin_g * group || cout % group != 0 {
        return Err(Error::shape("conv2d channel/group mismatch"));
    }
    if attr.strides.len() < 2 || attr.dilations.len() < 2 {
        return Err(Error::params("conv2d missing strides/dilations"));
    }
    need_pads(&attr.pads, 4)?;
    let (sh, sw) = (attr.strides[0], attr.strides[1]);
    let (pt, pl, pb, pr) = (attr.pads[0], attr.pads[1], attr.pads[2], attr.pads[3]);
    let (dh, dw) = (attr.dilations[0], attr.dilations[1]);
    let oh = conv_out_len(h, pt, pb, kh, sh, dh)?;
    let ow = conv_out_len(wd, pl, pr, kw, sw, dw)?;
    let params = vec![
        0,
        cin as u32,
        cout as u32,
        h as u32,
        wd as u32,
        kh as u32,
        kw as u32,
        sh as u32,
        sw as u32,
        pt as u32,
        pl as u32,
        dh as u32,
        dw as u32,
        oh as u32,
        ow as u32,
        group as u32,
        has_bias,
    ];
    let groups = tiled_groups(oh * ow, cout / group, n, group)?;
    Ok((params, vec![n, cout, oh, ow], groups))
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

fn deconv1d_params(
    x: &DevTensor,
    w: &DevTensor,
    attr: &ConvTransposeAttr,
    group: usize,
    has_bias: u32,
) -> Result<(Vec<u32>, Vec<usize>, [u32; 3])> {
    let (n, cin, lin) = (x.shape[0], x.shape[1], x.shape[2]);
    let (w_cin, cout_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
    if w_cin != cin {
        return Err(Error::shape(format!(
            "deconv1d weight cin {w_cin} != {cin}"
        )));
    }
    let cout = cout_g * group;
    if attr.strides.is_empty() || attr.dilations.is_empty() {
        return Err(Error::params("conv_transpose1d missing strides/dilations"));
    }
    need_pads(&attr.pads, 2)?;
    let (stride, pad0, pad1, dil) = (
        attr.strides[0],
        attr.pads[0],
        attr.pads[1],
        attr.dilations[0],
    );
    let out_pad = attr.output_padding.first().copied().unwrap_or(0);
    let lout = deconv_out_len(lin, pad0, pad1, k, stride, dil, out_pad)?;
    let params = vec![
        cin as u32,
        cout as u32,
        1,
        lin as u32,
        1,
        k as u32,
        1,
        stride as u32,
        0,
        pad0 as u32,
        1,
        dil as u32,
        1,
        lout as u32,
        group as u32,
        has_bias,
    ];
    let groups = tiled_groups(lout, cout_g, n, group)?;
    Ok((params, vec![n, cout, lout], groups))
}

fn deconv2d_params(
    x: &DevTensor,
    w: &DevTensor,
    attr: &ConvTransposeAttr,
    group: usize,
    has_bias: u32,
) -> Result<(Vec<u32>, Vec<usize>, [u32; 3])> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (w_cin, cout_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    if w_cin != cin {
        return Err(Error::shape(format!(
            "deconv2d weight cin {w_cin} != {cin}"
        )));
    }
    let cout = cout_g * group;
    if attr.strides.len() < 2 || attr.dilations.len() < 2 {
        return Err(Error::params("conv_transpose2d missing strides/dilations"));
    }
    need_pads(&attr.pads, 4)?;
    let (sh, sw) = (attr.strides[0], attr.strides[1]);
    let (pt, pl, pb, pr) = (attr.pads[0], attr.pads[1], attr.pads[2], attr.pads[3]);
    let (dh, dw) = (attr.dilations[0], attr.dilations[1]);
    let op_h = attr.output_padding.first().copied().unwrap_or(0);
    let op_w = attr.output_padding.get(1).copied().unwrap_or(0);
    let oh = deconv_out_len(h, pt, pb, kh, sh, dh, op_h)?;
    let ow = deconv_out_len(wd, pl, pr, kw, sw, dw, op_w)?;
    let params = vec![
        cin as u32,
        cout as u32,
        h as u32,
        wd as u32,
        kh as u32,
        kw as u32,
        sh as u32,
        sw as u32,
        pt as u32,
        pl as u32,
        dh as u32,
        dw as u32,
        oh as u32,
        ow as u32,
        group as u32,
        has_bias,
    ];
    let groups = tiled_groups(oh * ow, cout_g, n, group)?;
    Ok((params, vec![n, cout, oh, ow], groups))
}
