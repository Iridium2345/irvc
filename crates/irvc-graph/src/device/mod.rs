//! Device-resident graph execution.
//!
//! Values produced by backend kernels stay in device memory between nodes as
//! [`DevTensor`] handles; host-only nodes materialise host copies explicitly and
//! the results are uploaded again when a device node consumes them. Metadata
//! ops that only relabel shapes (`Identity`, `Reshape`, `Unsqueeze`, `Squeeze`,
//! `Shape`) operate on the handle without moving data.

mod ctx;
mod kernel;
mod ops;
mod select;
mod value;

pub(crate) use ctx::{DevCtx, prune_caches};
pub(crate) use kernel::exec_dev;
pub(crate) use value::{Src, Val};

/// Cache of host-computed small constants: `(owner, name) -> (f32 bits, handle)`.
pub type SmallCache = std::collections::HashMap<(u64, String), (Vec<u32>, irvc_backend::DevTensor)>;

use irvc_core::DType;

use crate::device_data;
use crate::exec::ExecCtx;
use crate::opspec;

/// Whether the source at `s` holds F32 data (device handles are F32).
pub(crate) fn is_f32(s: Option<&Option<Src<'_>>>) -> bool {
    matches!(s, Some(Some(src)) if src.dtype() == DType::F32)
}

/// Whether a tensor fits the device kernels: rank within `DEVICE_MAX_RANK` and
/// at least one element. Values outside stay on the host path.
fn dev_shape_ok(s: Option<&Option<Src<'_>>>) -> bool {
    match s {
        None => true,
        Some(None) => true,
        Some(Some(src)) => match src.shape() {
            Some(sh) => {
                sh.len() <= irvc_backend::DEVICE_MAX_RANK && sh.iter().product::<usize>() > 0
            }
            None => false,
        },
    }
}

fn is_dev(s: Option<&Option<Src<'_>>>) -> bool {
    matches!(s, Some(Some(Src::Env(_, Val::Dev(_)))))
}

/// Placement decision for one node on the device path.
pub(crate) enum DevPlan {
    /// A kernel from the device op table.
    Kernel,
    /// A data-movement op with its validated plan.
    Data(device_data::DataPlan),
}

/// Placement decision for a node: `None` keeps the node on the host path.
pub(crate) fn plan_node(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>]) -> Option<DevPlan> {
    if let Some(p) = device_data::plan(ctx, srcs) {
        return Some(DevPlan::Data(p));
    }
    can_run_dev(ctx, srcs).then_some(DevPlan::Kernel)
}

/// Whether the node can run on the device with the given inputs.
pub(crate) fn can_run_dev(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>]) -> bool {
    let op = ctx.op_type;
    let at = |i: usize| srcs.get(i);
    if opspec::unary_from_name(op).is_some() || op == "LeakyRelu" {
        return is_f32(at(0));
    }
    if opspec::binary_from_name(op).is_some() {
        return is_f32(at(0)) && is_f32(at(1));
    }
    // Reduce ops take device inputs only: a host-produced input (shape-derived
    // constant chain) stays on the host path, avoiding an upload and re-download.
    if matches!(op, "ReduceMean" | "ReduceSum") {
        return is_dev(at(0));
    }
    match op {
        "Identity" | "Shape" | "Reshape" | "Unsqueeze" | "Squeeze" => is_dev(at(0)),
        "Cast" => is_dev(at(0)) && ctx.attrs.int("to") == Some(1),
        "Softmax" | "AveragePool" => is_f32(at(0)),
        "Resize" => resize_dev_ok(srcs),
        "Conv" | "ConvTranspose" | "MatMul" | "Gemm" => is_f32(at(0)) && is_f32(at(1)),
        "Equal" | "Less" | "Greater" => select_ok(srcs, &[0, 1]),
        "Where" => is_dev(at(0)) && select_ok(srcs, &[0, 1, 2]),
        "CumSum" => cumsum_ok(srcs),
        "LayerNormalization" => ctx.n_outputs == 1 && all_f32(srcs, &[0, 1, 2]),
        "InstanceNormalization" => all_f32(srcs, &[0, 1, 2]),
        "BatchNormalization" => bn_ok(ctx, srcs),
        "GRU" => all_f32(srcs, &[0, 1, 2, 3]),
        _ => false,
    }
}

fn all_f32(srcs: &[Option<Src<'_>>], idxs: &[usize]) -> bool {
    idxs.iter().all(|&i| is_f32(srcs.get(i)))
}

fn select_ok(srcs: &[Option<Src<'_>>], idxs: &[usize]) -> bool {
    all_f32(srcs, idxs) && idxs.iter().all(|&i| dev_shape_ok(srcs.get(i)))
}

fn cumsum_ok(srcs: &[Option<Src<'_>>]) -> bool {
    is_f32(srcs.first())
        && dev_shape_ok(srcs.first())
        && srcs
            .get(1)
            .and_then(|s| s.as_ref().and_then(|v| v.host()))
            .is_some()
}

fn resize_dev_ok(srcs: &[Option<Src<'_>>]) -> bool {
    let at = |i: usize| srcs.get(i);
    is_f32(at(0))
        && at(3).is_none_or(|s| s.is_none())
        && at(2)
            .and_then(|s| s.as_ref().and_then(|x| x.host()))
            .or_else(|| at(1).and_then(|s| s.as_ref().and_then(|x| x.host())))
            .is_some()
}

fn bn_ok(ctx: &ExecCtx<'_>, srcs: &[Option<Src<'_>>]) -> bool {
    ctx.n_outputs == 1
        && is_f32(srcs.first())
        && (1..5).all(|i| {
            matches!(
                srcs.get(i),
                Some(Some(src)) if src.dtype() == DType::F32 && src.host().is_some()
            )
        })
}
