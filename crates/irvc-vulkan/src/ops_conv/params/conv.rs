//! Conv shader parameter packing for 1-D and 2-D kernels.

use irvc_backend::{ConvAttr, DevTensor, Epilogue};
use irvc_core::{Error, Result};

use super::{AxisGeom, need_pads, tiled_groups};

/// Epilogue written by the conv shader: `(code, alpha bits)` where code 0 is
/// none, 1 relu, 2 leaky relu with the alpha in the second word.
fn epilogue_words(ep: Epilogue) -> (u32, u32) {
    match ep {
        Epilogue::None => (0, 0),
        Epilogue::Relu => (1, 0),
        Epilogue::LeakyRelu(a) => (2, a.to_bits()),
    }
}

fn conv1d_dims(
    x: &DevTensor,
    w: &DevTensor,
    group: usize,
) -> Result<(usize, usize, usize, usize, usize)> {
    let (n, cin, lin) = (x.shape[0], x.shape[1], x.shape[2]);
    let (cout, cin_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
    if cin != cin_g * group || cout % group != 0 {
        return Err(Error::shape(format!(
            "conv1d channel mismatch: cin={cin} w_cin={cin_g} group={group} cout={cout}"
        )));
    }
    Ok((n, cin, cout, lin, k))
}

fn conv1d_geom(attr: &ConvAttr, k: usize) -> Result<AxisGeom> {
    if attr.strides.is_empty() || attr.dilations.is_empty() {
        return Err(Error::params("conv1d missing strides/dilations"));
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

pub(crate) fn conv1d_params(
    x: &DevTensor,
    w: &DevTensor,
    attr: &ConvAttr,
    group: usize,
    has_bias: u32,
) -> Result<(Vec<u32>, Vec<usize>, [u32; 3])> {
    let (n, cin, cout, lin, k) = conv1d_dims(x, w, group)?;
    let g = conv1d_geom(attr, k)?;
    let lout = g.conv_out_len(lin)?;
    let (ep_code, ep_alpha) = epilogue_words(attr.epilogue);
    let params = vec![
        0,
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
        ep_code,
        ep_alpha,
    ];
    let groups = tiled_groups(lout, cout / group, n, group)?;
    Ok((params, vec![n, cout, lout], groups))
}

fn conv2d_dims(
    x: &DevTensor,
    w: &DevTensor,
    group: usize,
) -> Result<(usize, usize, usize, usize, usize, usize, usize)> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (cout, cin_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    if cin != cin_g * group || cout % group != 0 {
        return Err(Error::shape("conv2d channel/group mismatch"));
    }
    Ok((n, cin, cout, h, wd, kh, kw))
}

fn conv2d_geom(attr: &ConvAttr, kh: usize, kw: usize) -> Result<(AxisGeom, AxisGeom)> {
    if attr.strides.len() < 2 || attr.dilations.len() < 2 {
        return Err(Error::params("conv2d missing strides/dilations"));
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

pub(crate) fn conv2d_params(
    x: &DevTensor,
    w: &DevTensor,
    attr: &ConvAttr,
    group: usize,
    has_bias: u32,
) -> Result<(Vec<u32>, Vec<usize>, [u32; 3])> {
    let (n, cin, cout, h, wd, kh, kw) = conv2d_dims(x, w, group)?;
    let (gh, gw) = conv2d_geom(attr, kh, kw)?;
    let oh = gh.conv_out_len(h)?;
    let ow = gw.conv_out_len(wd)?;
    let (ep_code, ep_alpha) = epilogue_words(attr.epilogue);
    let params = vec![
        0,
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
        ep_code,
        ep_alpha,
    ];
    let groups = tiled_groups(oh * ow, cout / group, n, group)?;
    Ok((params, vec![n, cout, oh, ow], groups))
}
