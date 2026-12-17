//! ConvTranspose shader parameter packing for 1-D and 2-D kernels.

use irvc_backend::{ConvTransposeAttr, DevTensor};
use irvc_core::{Error, Result};

use super::{AxisGeom, need_pads, tiled_groups};

fn deconv1d_dims(x: &DevTensor, w: &DevTensor) -> Result<(usize, usize, usize, usize, usize)> {
    let (n, cin, lin) = (x.shape[0], x.shape[1], x.shape[2]);
    let (w_cin, cout_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
    if w_cin != cin {
        return Err(Error::shape(format!(
            "deconv1d weight cin {w_cin} != {cin}"
        )));
    }
    Ok((n, cin, cout_g, k, lin))
}

fn deconv1d_geom(attr: &ConvTransposeAttr, k: usize) -> Result<AxisGeom> {
    if attr.strides.is_empty() || attr.dilations.is_empty() {
        return Err(Error::params("conv_transpose1d missing strides/dilations"));
    }
    need_pads(&attr.pads, 2)?;
    Ok(AxisGeom {
        pad0: attr.pads[0],
        pad1: attr.pads[1],
        k,
        stride: attr.strides[0],
        dil: attr.dilations[0],
    })
}

pub(crate) fn deconv1d_params(
    x: &DevTensor,
    w: &DevTensor,
    attr: &ConvTransposeAttr,
    group: usize,
    has_bias: u32,
) -> Result<(Vec<u32>, Vec<usize>, [u32; 3])> {
    let (n, cin, cout_g, k, lin) = deconv1d_dims(x, w)?;
    let cout = cout_g * group;
    let g = deconv1d_geom(attr, k)?;
    let out_pad = attr.output_padding.first().copied().unwrap_or(0);
    let lout = g.deconv_out_len(lin, out_pad)?;
    let params = vec![
        cin as u32,
        cout as u32,
        1,
        lin as u32,
        1,
        g.k as u32,
        1,
        g.stride as u32,
        0,
        g.pad0 as u32,
        1,
        g.dil as u32,
        1,
        lout as u32,
        group as u32,
        has_bias,
    ];
    let groups = tiled_groups(lout, cout_g, n, group)?;
    Ok((params, vec![n, cout, lout], groups))
}

fn deconv2d_dims(
    x: &DevTensor,
    w: &DevTensor,
) -> Result<(usize, usize, usize, usize, usize, usize, usize)> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (w_cin, cout_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    if w_cin != cin {
        return Err(Error::shape(format!(
            "deconv2d weight cin {w_cin} != {cin}"
        )));
    }
    Ok((n, cin, cout_g, h, wd, kh, kw))
}

fn deconv2d_geom(attr: &ConvTransposeAttr, kh: usize, kw: usize) -> Result<(AxisGeom, AxisGeom)> {
    if attr.strides.len() < 2 || attr.dilations.len() < 2 {
        return Err(Error::params("conv_transpose2d missing strides/dilations"));
    }
    need_pads(&attr.pads, 4)?;
    let gh = AxisGeom {
        pad0: attr.pads[0],
        pad1: attr.pads[2],
        k: kh,
        stride: attr.strides[0],
        dil: attr.dilations[0],
    };
    let gw = AxisGeom {
        pad0: attr.pads[1],
        pad1: attr.pads[3],
        k: kw,
        stride: attr.strides[1],
        dil: attr.dilations[1],
    };
    Ok((gh, gw))
}

pub(crate) fn deconv2d_params(
    x: &DevTensor,
    w: &DevTensor,
    attr: &ConvTransposeAttr,
    group: usize,
    has_bias: u32,
) -> Result<(Vec<u32>, Vec<usize>, [u32; 3])> {
    let (n, cin, cout_g, h, wd, kh, kw) = deconv2d_dims(x, w)?;
    let cout = cout_g * group;
    let (gh, gw) = deconv2d_geom(attr, kh, kw)?;
    let op_h = attr.output_padding.first().copied().unwrap_or(0);
    let op_w = attr.output_padding.get(1).copied().unwrap_or(0);
    let oh = gh.deconv_out_len(h, op_h)?;
    let ow = gw.deconv_out_len(wd, op_w)?;
    let params = vec![
        cin as u32,
        cout as u32,
        h as u32,
        wd as u32,
        kh as u32,
        kw as u32,
        gh.stride as u32,
        gw.stride as u32,
        gh.pad0 as u32,
        gw.pad0 as u32,
        gh.dil as u32,
        gw.dil as u32,
        oh as u32,
        ow as u32,
        group as u32,
        has_bias,
    ];
    let groups = tiled_groups(oh * ow, cout_g, n, group)?;
    Ok((params, vec![n, cout, oh, ow], groups))
}
