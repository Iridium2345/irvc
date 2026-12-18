//! CPU kernels for Conv and ConvTranspose (1-D and 2-D).

mod conv1d;
mod conv2d;
mod conv2d_panel;
mod conv_transpose1d;
mod deconv1d;
mod deconv2d;
mod deconv2d_job;
mod deconv2d_weight;
mod deconv_run;
pub mod pack_cache;

/// Drop every cached packed ConvTranspose weight.
pub fn clear_pack_cache() {
    pack_cache::clear();
}

use irvc_backend::{ConvAttr, ConvTransposeAttr, Epilogue};
use irvc_core::{Error, Result, Tensor};

fn bias_vec(b: Option<&Tensor>, cout: usize) -> Result<Option<&[f32]>> {
    match b {
        None => Ok(None),
        Some(t) => {
            let s = t.as_f32()?;
            if s.len() != cout {
                return Err(Error::shape(format!("conv bias len {} != {cout}", s.len())));
            }
            Ok(Some(s))
        }
    }
}

/// Checked 1-D convolution attributes: stride, pad0, pad1, dilation.
fn conv1d_attr(a: &ConvAttr) -> Result<(usize, usize, usize, usize)> {
    if a.strides.len() != 1 || a.pads.len() != 2 || a.dilations.len() != 1 {
        return Err(Error::shape("conv1d expects 1 stride, 2 pads, 1 dilation"));
    }
    let (stride, pad0, pad1, dil) = (a.strides[0], a.pads[0], a.pads[1], a.dilations[0]);
    if stride == 0 || dil == 0 {
        return Err(Error::shape("conv1d stride and dilation must be >= 1"));
    }
    Ok((stride, pad0, pad1, dil))
}

/// Checked 1-D transposed-convolution attributes plus output padding.
fn deconv1d_attr(a: &ConvTransposeAttr) -> Result<(usize, usize, usize, usize, usize)> {
    if a.strides.len() != 1 || a.pads.len() != 2 || a.dilations.len() != 1 {
        return Err(Error::shape(
            "deconv1d expects 1 stride, 2 pads, 1 dilation",
        ));
    }
    if a.output_padding.len() > 1 {
        return Err(Error::shape("deconv1d expects at most one output pad"));
    }
    let (stride, pad0, pad1, dil) = (a.strides[0], a.pads[0], a.pads[1], a.dilations[0]);
    if stride == 0 || dil == 0 {
        return Err(Error::shape("deconv1d stride and dilation must be >= 1"));
    }
    let out_pad = a.output_padding.first().copied().unwrap_or(0);
    Ok((stride, pad0, pad1, dil, out_pad))
}

pub fn conv(x: &Tensor, w: &Tensor, b: Option<&Tensor>, a: &ConvAttr) -> Result<Tensor> {
    // The activation fold exists for device kernels, where the standalone
    // activation is its own dispatch. The graph executor records an epilogue
    // only for backends with device memory, so a host caller passing one gets
    // a clear error instead of a silently unactivated result.
    if a.epilogue != Epilogue::None {
        return Err(Error::unsupported(
            "cpu conv cannot apply a folded activation epilogue",
        ));
    }
    match x.rank() {
        3 => conv1d::conv1d(x, w, b, a),
        4 => conv2d::conv2d(x, w, b, a),
        r => Err(Error::backend(format!("conv supports rank 3/4, got {r}"))),
    }
}

fn out_len(in_len: usize, pads: (usize, usize), k: usize, stride: usize, dil: usize) -> usize {
    let eff = dil * (k - 1) + 1;
    let (pad0, pad1) = pads;
    (in_len + pad0 + pad1).saturating_sub(eff) / stride + 1
}

pub fn conv_transpose(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    a: &ConvTransposeAttr,
) -> Result<Tensor> {
    match x.rank() {
        3 => conv_transpose1d::conv_transpose1d(x, w, b, a),
        4 => deconv2d::conv_transpose2d(x, w, b, a),
        r => Err(Error::backend(format!(
            "conv_transpose supports rank 3/4, got {r}"
        ))),
    }
}

fn deconv_out_len(
    in_len: usize,
    pads: (usize, usize, usize),
    k: usize,
    stride: usize,
    dil: usize,
) -> usize {
    let (pad0, pad1, out_pad) = pads;
    ((in_len.saturating_sub(1)) * stride + dil * (k - 1) + 1 + out_pad).saturating_sub(pad0 + pad1)
}
