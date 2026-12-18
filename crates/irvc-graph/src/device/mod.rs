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
        "Identity" | "Shape" => is_dev(at(0)),
        "Cast" => is_dev(at(0)) && ctx.attrs.int("to") == Some(1),
        "Reshape" | "Unsqueeze" | "Squeeze" => is_dev(at(0)),
        "Softmax" | "AveragePool" => is_f32(at(0)),
        "Resize" => {
            is_f32(at(0))
                && at(3).is_none_or(|s| s.is_none())
                && at(2)
                    .and_then(|s| s.as_ref().and_then(|x| x.host()))
                    .or_else(|| at(1).and_then(|s| s.as_ref().and_then(|x| x.host())))
                    .is_some()
        }
        "Conv" | "ConvTranspose" | "MatMul" | "Gemm" => is_f32(at(0)) && is_f32(at(1)),
        "Equal" | "Less" | "Greater" => is_f32(at(0)) && is_f32(at(1)),
        "Where" => is_dev(at(0)) && is_f32(at(1)) && is_f32(at(2)),
        "CumSum" => is_f32(at(0)) && at(1).and_then(|s| s.as_ref().and_then(|v| v.host())).is_some(),
        "LayerNormalization" => {
            ctx.n_outputs == 1 && is_f32(at(0)) && is_f32(at(1)) && is_f32(at(2))
        }
        "InstanceNormalization" => is_f32(at(0)) && is_f32(at(1)) && is_f32(at(2)),
        "BatchNormalization" => {
            ctx.n_outputs == 1
                && is_f32(at(0))
                && (1..5).all(|i| {
                    matches!(at(i), Some(Some(src)) if src.dtype() == DType::F32 && src.host().is_some())
                })
        }
        "GRU" => (0..4).all(|i| is_f32(at(i))),
        _ => false,
    }
}
