//! Conv / conv_transpose geometry validation and parameter packing.

mod conv;
mod deconv;

pub(super) use conv::{conv1d_params, conv2d_params};
pub(super) use deconv::{deconv1d_params, deconv2d_params};

use irvc_core::{Error, Result};

fn ceil_div(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

pub(super) fn need_pads(pads: &[usize], n: usize) -> Result<()> {
    if pads.len() < n {
        return Err(Error::params(format!(
            "expected {n} pads, got {}",
            pads.len()
        )));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct AxisGeom {
    pub(super) pad0: usize,
    pub(super) pad1: usize,
    pub(super) k: usize,
    pub(super) stride: usize,
    pub(super) dil: usize,
}

impl AxisGeom {
    pub(super) fn conv_out_len(&self, in_len: usize) -> Result<usize> {
        if self.k == 0 || self.stride == 0 {
            return Err(Error::params("conv kernel/stride must be non-zero"));
        }
        let eff = self
            .dil
            .checked_mul(self.k - 1)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| Error::params("conv dilation overflow"))?;
        let total = in_len + self.pad0 + self.pad1;
        if total < eff {
            return Err(Error::shape(format!(
                "conv input {in_len} with pads {}/{} smaller than kernel extent {eff}",
                self.pad0, self.pad1
            )));
        }
        Ok((total - eff) / self.stride + 1)
    }

    pub(super) fn deconv_out_len(&self, in_len: usize, out_pad: usize) -> Result<usize> {
        if in_len == 0 || self.k == 0 || self.stride == 0 {
            return Err(Error::params(
                "conv_transpose empty input or zero kernel/stride",
            ));
        }
        let eff = self
            .dil
            .checked_mul(self.k - 1)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| Error::params("conv_transpose dilation overflow"))?;
        let base = (in_len - 1) * self.stride + eff + out_pad;
        if base < self.pad0 + self.pad1 {
            return Err(Error::shape("conv_transpose output length negative"));
        }
        Ok(base - self.pad0 - self.pad1)
    }
}

/// Tiled workgroup counts: spatial tiles, channel tiles per group, batch*group.
pub(super) fn tiled_groups(
    spatial: usize,
    cout_g: usize,
    n: usize,
    group: usize,
) -> Result<[u32; 3]> {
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
