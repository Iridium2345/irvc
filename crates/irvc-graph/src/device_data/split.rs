//! Device plan for `Split`: one `SliceSpec` per output along the split axis.
//!
//! Sizes come from the optional second input, else from the `split` attribute,
//! else the dimension divides evenly across the node outputs (same order as
//! the host implementation). A plan that cannot be validated returns `None`
//! and the node keeps running on the host path.

use irvc_backend::{DEVICE_MAX_RANK as MAX_RANK, SliceSpec};

use super::{DataPlan, ints_arg, nonempty};
use crate::exec::ExecCtx;
use crate::host_ops;

fn split_sizes(ctx: &ExecCtx<'_>, sizes_in: Option<Vec<i64>>, dim: usize) -> Option<Vec<usize>> {
    let sizes = match sizes_in {
        Some(v) => Some(v),
        None => ctx.attrs.ints("split"),
    };
    let n = ctx.n_outputs;
    let sz: Vec<usize> = match sizes {
        Some(v) => v
            .iter()
            .map(|&x| usize::try_from(x).ok())
            .collect::<Option<_>>()?,
        None => {
            if n == 0 || !dim.is_multiple_of(n) {
                return None;
            }
            vec![dim / n; n]
        }
    };
    if sz.len() != n || sz.iter().sum::<usize>() != dim {
        return None;
    }
    Some(sz)
}

fn slice_spec(shape: &[usize], ax: usize, start: i64, size: usize) -> Option<SliceSpec> {
    let mut out_shape = shape.to_vec();
    out_shape[ax] = size;
    nonempty(&out_shape)?;
    let mut starts = vec![0i64; shape.len()];
    starts[ax] = start;
    Some(SliceSpec {
        out_shape,
        starts,
        steps: vec![1i64; shape.len()],
    })
}

pub(super) fn plan(
    ctx: &ExecCtx<'_>,
    srcs: &[Option<super::Src<'_>>],
    shape: &[usize],
) -> Option<DataPlan> {
    if shape.len() > MAX_RANK {
        return None;
    }
    let ax = host_ops::norm_axis(ctx.attrs.int_or("axis", 0), shape.len()).ok()?;
    let dim = shape[ax];
    let sizes = split_sizes(ctx, ints_arg(srcs, 1)?, dim)?;
    let mut specs = Vec::with_capacity(sizes.len());
    let mut start = 0i64;
    for &sz in &sizes {
        specs.push(slice_spec(shape, ax, start, sz)?);
        start += sz as i64;
    }
    Some(DataPlan::Split { specs })
}
