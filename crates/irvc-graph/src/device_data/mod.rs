//! Device execution of the data-movement ops (Pad / Slice / Split / Transpose /
//! Concat / Gather). Plans reuse the `host_ops` validation helpers, so both
//! paths reject bad parameters with the same errors. A node whose data is not
//! F32, whose rank exceeds the device limit, whose output is empty, or whose
//! parameters do not form a valid plan keeps running through the host path.

use irvc_backend::{DEVICE_MAX_RANK as MAX_RANK, DevTensor, PadSpec, SliceSpec};
use irvc_core::Result;

use crate::device::{DevCtx, Src, Val, is_f32};
use crate::exec::ExecCtx;
use crate::host_ops;

mod split;

/// Validated device plan for one data-movement node.
pub(crate) enum DataPlan {
    Pad(PadSpec),
    Slice(SliceSpec),
    Split {
        specs: Vec<SliceSpec>,
    },
    Transpose(Vec<usize>),
    Concat {
        axis: usize,
    },
    Gather {
        indices: Vec<i64>,
        idx_shape: Vec<usize>,
        axis: usize,
    },
}

fn shape_of<'a>(src: Option<&'a Option<Src<'_>>>) -> Option<&'a [usize]> {
    src.and_then(|s| s.as_ref()).and_then(|s| s.shape())
}

/// Integer input at `i`: `Some(Some(v))` for a host tensor, `Some(None)` when
/// the input is absent, `None` when it is device-resident or not integer data.
fn ints_arg(srcs: &[Option<Src<'_>>], i: usize) -> Option<Option<Vec<i64>>> {
    match srcs.get(i) {
        Some(Some(s)) => match s.host() {
            Some(t) => t.to_i64_vec().ok().map(Some),
            None => None,
        },
        _ => Some(None),
    }
}

/// Scalar input at `i`, with the same empty-tensor default as the host path.
fn float_arg(srcs: &[Option<Src<'_>>], i: usize) -> Option<Option<f32>> {
    match srcs.get(i) {
        Some(Some(s)) => match s.host() {
            Some(t) => t
                .as_f32()
                .ok()
                .map(|v| v.first().copied().unwrap_or(0.0))
                .map(Some),
            None => None,
        },
        _ => Some(None),
    }
}

fn nonempty(shape: &[usize]) -> Option<usize> {
    let n: usize = shape.iter().product();
    (n > 0).then_some(n)
}

fn plan_pad(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>], shape: &[usize]) -> Option<DataPlan> {
    if shape.len() > MAX_RANK {
        return None;
    }
    let mode = ctx
        .attrs
        .string("mode")
        .unwrap_or_else(|| "constant".into());
    let pads = match ints_arg(srcs, 1)? {
        Some(v) => v,
        None => ctx.attrs.ints("pads")?,
    };
    let value = match float_arg(srcs, 2)? {
        Some(v) => v,
        None => ctx.attrs.float_or("value", 0.0),
    };
    let out_shape = host_ops::pad_shape(shape, &pads, &mode).ok()?;
    nonempty(&out_shape)?;
    Some(DataPlan::Pad(PadSpec {
        out_shape,
        pads,
        fill: value,
    }))
}

fn plan_slice(srcs: &[Option<Src<'_>>], shape: &[usize]) -> Option<DataPlan> {
    if shape.len() > MAX_RANK {
        return None;
    }
    let starts = ints_arg(srcs, 1)??;
    let ends = ints_arg(srcs, 2)??;
    let axes = ints_arg(srcs, 3)?.unwrap_or_default();
    let steps = ints_arg(srcs, 4)?.unwrap_or_default();
    let sr = host_ops::slice_ranges(shape, &starts, &ends, &axes, &steps).ok()?;
    nonempty(&sr.out_shape)?;
    let mut first = Vec::with_capacity(sr.ranges.len());
    let mut stride = Vec::with_capacity(sr.ranges.len());
    for r in &sr.ranges {
        let (s, st) = match r.as_slice() {
            [] => (0, 1),
            [v] => (*v as i64, 1),
            [a, b, ..] => (*a as i64, *b as i64 - *a as i64),
        };
        first.push(s);
        stride.push(st);
    }
    Some(DataPlan::Slice(SliceSpec {
        out_shape: sr.out_shape,
        starts: first,
        steps: stride,
    }))
}

fn plan_transpose(ctx: &ExecCtx<'_>, shape: &[usize]) -> Option<DataPlan> {
    if shape.len() > MAX_RANK {
        return None;
    }
    let perm = host_ops::transpose_perm(ctx.attrs.ints("perm").as_deref(), shape.len()).ok()?;
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    nonempty(&out_shape)?;
    Some(DataPlan::Transpose(perm))
}

fn plan_concat(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>]) -> Option<DataPlan> {
    let mut shapes: Vec<&[usize]> = Vec::with_capacity(srcs.len());
    for i in 0..srcs.len() {
        if !is_f32(srcs.get(i)) {
            return None;
        }
        let s = shape_of(srcs.get(i))?;
        if s.len() > MAX_RANK {
            return None;
        }
        shapes.push(s);
    }
    let plan = host_ops::concat_plan(&shapes, ctx.attrs.int_or("axis", 0)).ok()?;
    nonempty(&plan.out_shape)?;
    Some(DataPlan::Concat { axis: plan.axis })
}

fn plan_gather(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>], shape: &[usize]) -> Option<DataPlan> {
    let idx_shape = shape_of(srcs.get(1))?.to_vec();
    let indices = ints_arg(srcs, 1)??;
    let plan = host_ops::gather_plan(shape, &idx_shape, ctx.attrs.int_or("axis", 0)).ok()?;
    let checked = host_ops::gather_indices(&indices, plan.dim).ok()?;
    nonempty(&plan.out_shape)?;
    Some(DataPlan::Gather {
        indices: checked.into_iter().map(|v| v as i64).collect(),
        idx_shape,
        axis: plan.axis,
    })
}

/// Device plan for a data-movement node, or `None` when the node is not one of
/// them or cannot run on the device.
pub(crate) fn plan(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>]) -> Option<DataPlan> {
    let op = ctx.op_type;
    if !matches!(
        op,
        "Pad" | "Slice" | "Split" | "Transpose" | "Concat" | "Gather"
    ) {
        return None;
    }
    if !is_f32(srcs.first()) {
        return None;
    }
    let shape = shape_of(srcs.first())?;
    if op == "Pad" {
        return plan_pad(ctx, srcs, shape);
    }
    if op == "Slice" {
        return plan_slice(srcs, shape);
    }
    if op == "Split" {
        return split::plan(ctx, srcs, shape);
    }
    if op == "Transpose" {
        return plan_transpose(ctx, shape);
    }
    if op == "Concat" {
        return plan_concat(ctx, srcs);
    }
    plan_gather(ctx, srcs, shape)
}

/// Device tensors a data-movement node reads as data inputs.
fn data_inputs(op: &str, n_inputs: usize) -> Vec<usize> {
    match op {
        "Pad" | "Slice" | "Split" | "Transpose" | "Gather" => vec![0],
        "Concat" => (0..n_inputs).collect(),
        _ => Vec::new(),
    }
}

/// Execute a planned data-movement node on the device.
pub(crate) fn exec(
    ctx: &ExecCtx<'_>,
    dc: &mut DevCtx<'_>,
    srcs: &[Option<Src<'_>>],
    plan: &DataPlan,
) -> Result<Vec<Val>> {
    let op = ctx.op_type;
    dc.ensure(&data_inputs(op, srcs.len()), srcs)?;
    let dev = dc.dev;
    let data = dc.req(srcs, 0, op, ctx.name)?;
    let out = match plan {
        DataPlan::Pad(spec) => dev.pad(data, spec)?,
        DataPlan::Slice(spec) => dev.slice(data, spec)?,
        DataPlan::Split { specs } => {
            let mut outs: Vec<Val> = Vec::with_capacity(specs.len());
            for spec in specs {
                match dev.slice(data, spec) {
                    Ok(t) => outs.push(Val::Dev(t)),
                    Err(e) => {
                        for t in outs {
                            if let Val::Dev(t) = t {
                                dev.release(t);
                            }
                        }
                        return Err(e);
                    }
                }
            }
            return Ok(outs);
        }
        DataPlan::Transpose(perm) => dev.transpose(data, perm)?,
        DataPlan::Concat { axis } => {
            let mut ins: Vec<&DevTensor> = Vec::with_capacity(srcs.len());
            for i in 0..srcs.len() {
                ins.push(dc.req(srcs, i, op, ctx.name)?);
            }
            dev.concat(&ins, *axis)?
        }
        DataPlan::Gather {
            indices,
            idx_shape,
            axis,
        } => dev.gather(data, indices, idx_shape, *axis)?,
    };
    Ok(vec![Val::Dev(out)])
}
