//! GRU kernel parameter packing and launch.

use irvc_backend::{DevGruOutput, DevTensor, GruAttr};
use irvc_core::{Error, Result};

use crate::Shader;
use crate::batch::Launch;
use crate::vk::VkCtx;

pub(crate) struct GruInputs<'a> {
    pub x: &'a DevTensor,
    pub w: &'a DevTensor,
    pub r: &'a DevTensor,
    pub b: &'a DevTensor,
}

struct GruDims {
    seq: usize,
    batch: usize,
    input: usize,
    h: usize,
    dirs: usize,
    reverse_only: bool,
}

fn gru_attr_check(attr: &GruAttr) -> Result<(usize, bool, usize)> {
    let h = attr.hidden_size;
    if attr.layout != 0 {
        return Err(Error::unsupported("vulkan GRU layout=1"));
    }
    if h == 0 || h > 256 {
        return Err(Error::unsupported(&format!(
            "vulkan GRU hidden_size {h} (must be 1..=256)"
        )));
    }
    let bidir = attr.direction == "bidirectional";
    let reverse_only = attr.direction == "reverse";
    if attr.direction != "forward" && !bidir && !reverse_only {
        return Err(Error::params(format!(
            "unknown GRU direction {}",
            attr.direction
        )));
    }
    Ok((h, reverse_only, if bidir { 2 } else { 1 }))
}

fn gru_dims(ins: &GruInputs<'_>, attr: &GruAttr) -> Result<GruDims> {
    let (h, reverse_only, dirs) = gru_attr_check(attr)?;
    if ins.x.shape.len() != 3 {
        return Err(Error::shape("GRU expects rank-3 input"));
    }
    let (seq, batch, input) = (ins.x.shape[0], ins.x.shape[1], ins.x.shape[2]);
    if ins.w.shape != vec![dirs, 3 * h, input]
        || ins.r.shape != vec![dirs, 3 * h, h]
        || ins.b.shape != vec![dirs, 6 * h]
    {
        return Err(Error::shape(format!(
            "GRU weight shapes {:?} {:?} {:?} mismatch for dirs={dirs} h={h} input={input}",
            ins.w.shape, ins.r.shape, ins.b.shape
        )));
    }
    Ok(GruDims {
        seq,
        batch,
        input,
        h,
        dirs,
        reverse_only,
    })
}

fn gru_params(d: &GruDims, attr: &GruAttr) -> Vec<u32> {
    [
        d.seq as u32,
        d.batch as u32,
        d.input as u32,
        d.h as u32,
        d.dirs as u32,
        u32::from(attr.linear_before_reset),
        u32::from(d.reverse_only),
    ]
    .to_vec()
}

fn gru_launch_shape(d: &GruDims) -> Result<(Vec<usize>, Vec<usize>, [u32; 3])> {
    let y_shape = vec![d.seq, d.dirs, d.batch, d.h];
    let yh_shape = vec![d.dirs, d.batch, d.h];
    let groups = [
        u32::try_from(d.dirs * d.batch).map_err(|_| Error::shape("GRU batch overflow"))?,
        1,
        1,
    ];
    Ok((y_shape, yh_shape, groups))
}

pub(crate) fn gru_op(ctx: &mut VkCtx, ins: &GruInputs<'_>, attr: &GruAttr) -> Result<DevGruOutput> {
    let d = gru_dims(ins, attr)?;
    let params = gru_params(&d, attr);
    let (y_shape, yh_shape, groups) = gru_launch_shape(&d)?;
    let outs = ctx.launch(&Launch {
        shader: Shader::Gru,
        groups,
        ins: [Some(ins.x), Some(ins.w), Some(ins.r), Some(ins.b)],
        params: &params,
        out_shapes: &[y_shape, yh_shape],
    })?;
    if outs.len() != 2 {
        return Err(Error::backend("vulkan GRU returned wrong output count"));
    }
    let mut it = outs.into_iter();
    let y = it.next().expect("two outputs");
    let y_h = it.next().expect("two outputs");
    Ok(DevGruOutput { y, y_h })
}
