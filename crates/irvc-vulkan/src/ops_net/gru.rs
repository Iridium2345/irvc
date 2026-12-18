//! GRU kernel parameter packing and launch.
//!
//! A GRU recurrence walks the sequence one step at a time inside one workgroup
//! per (direction, batch), so a dispatch's GPU time is linear in its step
//! count. The op splits the sequence into chunks of at most [`gru_chunk_steps`]
//! steps and submits each chunk as its own batch; the hidden state crosses a
//! chunk boundary through the `y` frame the previous step wrote.

use irvc_backend::{DevGruOutput, DevTensor, GruAttr};
use irvc_core::{Error, Result};

use crate::Shader;
use crate::batch::Dispatch;
use crate::ops_data::numel;
use crate::vk::VkCtx;

/// GPU work budget of one GRU dispatch, in weight elements touched per step
/// summed over the chunk (`3 * hidden * (input + hidden)` per step).
///
/// Calibrated on the target GPU (Radeon 890M, RADV): the recurrence costs
/// ~0.53 ms per step at hidden=256, input=384 (491,520 elements), i.e. ~0.93M
/// elements per ms. A chunk of at most 64M elements therefore stays under
/// ~72 ms of GPU time at any sequence length, well below the ~2 s device
/// watchdog that one full-sequence dispatch (seq=2272, ~1.2 s) tripped.
pub(crate) const GRU_DISPATCH_WORK: usize = 64 << 20;

/// Weight elements one GRU step touches for a given shape.
fn step_work(hidden: usize, input: usize) -> usize {
    3 * hidden * (input + hidden)
}

/// Sequence steps one GRU dispatch covers: the largest count whose per-step
/// work stays within [`GRU_DISPATCH_WORK`] (at least one, at most one whole
/// sequence).
pub(crate) fn gru_chunk_steps(hidden: usize, input: usize, seq: usize) -> usize {
    let work = step_work(hidden, input).max(1);
    (GRU_DISPATCH_WORK / work).max(1).min(seq.max(1))
}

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

/// Push constants for one chunk: the GRU shape, which sequence steps this
/// chunk covers, and whether it is the final chunk (only the final chunk
/// writes `y_h`).
fn gru_params(d: &GruDims, attr: &GruAttr, start: usize, count: usize, last: bool) -> Vec<u32> {
    [
        d.seq as u32,
        d.batch as u32,
        d.input as u32,
        d.h as u32,
        d.dirs as u32,
        u32::from(attr.linear_before_reset),
        u32::from(d.reverse_only),
        start as u32,
        count as u32,
        u32::from(last),
    ]
    .to_vec()
}

fn gru_groups(d: &GruDims) -> Result<[u32; 3]> {
    let groups = u32::try_from(d.dirs * d.batch).map_err(|_| Error::shape("GRU batch overflow"))?;
    Ok([groups, 1, 1])
}

pub(crate) fn gru_op(ctx: &mut VkCtx, ins: &GruInputs<'_>, attr: &GruAttr) -> Result<DevGruOutput> {
    let d = gru_dims(ins, attr)?;
    let groups = gru_groups(&d)?;
    let y_shape = vec![d.seq, d.dirs, d.batch, d.h];
    let yh_shape = vec![d.dirs, d.batch, d.h];
    let (y_id, _) = ctx.new_slot(numel(&y_shape))?;
    let yh_id = match ctx.new_slot(numel(&yh_shape)) {
        Ok((id, _)) => id,
        Err(e) => {
            ctx.drop_slot(y_id);
            return Err(e);
        }
    };
    let y = ctx.handle(y_id, y_shape);
    let y_h = ctx.handle(yh_id, yh_shape);
    let chunk = gru_chunk_steps(d.h, d.input, d.seq);
    let mut start = 0usize;
    while start < d.seq {
        let count = chunk.min(d.seq - start);
        let params = gru_params(&d, attr, start, count, start + count == d.seq);
        // Every chunk is its own batch: the submission carrying a GRU chunk
        // holds no other dispatch, so its GPU time is the chunk bound.
        let res = (|| -> Result<()> {
            ctx.flush()?;
            ctx.launch_into(
                &[&y, &y_h],
                &Dispatch {
                    shader: Shader::Gru,
                    groups,
                    ins: [Some(ins.x), Some(ins.w), Some(ins.r), Some(ins.b)],
                    params: &params,
                },
            )?;
            ctx.flush()
        })();
        if let Err(e) = res {
            ctx.drop_slot(y_id);
            ctx.drop_slot(yh_id);
            return Err(e);
        }
        start += count;
    }
    Ok(DevGruOutput { y, y_h })
}
