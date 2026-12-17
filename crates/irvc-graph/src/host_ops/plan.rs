//! Shape and parameter plans for the data-movement ops. The host kernels and
//! the device routing path both derive their layouts and validation errors from
//! these helpers so the rules live in one place.

use irvc_core::{Error, Result};

use super::norm_axis;

/// Per-axis source index list of every output coordinate in a slice.
pub struct SliceRanges {
    pub out_shape: Vec<usize>,
    pub ranges: Vec<Vec<usize>>,
}

/// Source index list of one sliced axis (`step` is non-zero).
fn slice_axis_range(dim: usize, start: i64, end: i64, step: i64) -> Vec<usize> {
    if dim == 0 {
        return Vec::new();
    }
    let dim_i = dim as i64;
    let s = if start < 0 { start + dim_i } else { start };
    let e = if end < 0 { end + dim_i } else { end };
    let (s, e) = if step > 0 {
        (s.clamp(0, dim_i), e.clamp(0, dim_i))
    } else {
        (s.clamp(0, dim_i - 1), e.clamp(-1, dim_i - 1))
    };
    let mut r = Vec::new();
    let mut v = s;
    while if step > 0 { v < e } else { v > e } {
        r.push(v as usize);
        v += step;
    }
    r
}

/// Resolve ONNX slice arguments against `shape` (negative/clamped bounds,
/// negative steps; non-sliced axes keep their full range).
pub fn slice_ranges(
    shape: &[usize],
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<SliceRanges> {
    let rank = shape.len();
    if starts.len() != ends.len() {
        return Err(Error::shape("slice: starts/ends length mismatch"));
    }
    let axes: Vec<usize> = if axes.is_empty() {
        (0..starts.len() as i64)
            .map(|i| norm_axis(i, rank))
            .collect::<Result<Vec<_>>>()?
    } else {
        axes.iter()
            .map(|&a| norm_axis(a, rank))
            .collect::<Result<Vec<_>>>()?
    };
    if axes.len() != starts.len() {
        return Err(Error::shape("slice: axes length mismatch"));
    }
    let mut ranges: Vec<Vec<usize>> = (0..rank).map(|d| (0..shape[d]).collect()).collect();
    for i in 0..starts.len() {
        let step = steps.get(i).copied().unwrap_or(1);
        if step == 0 {
            return Err(Error::shape("slice: step 0"));
        }
        let ax = axes[i];
        ranges[ax] = slice_axis_range(shape[ax], starts[i], ends[i], step);
    }
    let out_shape: Vec<usize> = ranges.iter().map(|r| r.len()).collect();
    Ok(SliceRanges { out_shape, ranges })
}

/// Output shape of a constant-mode `Pad` on `shape`.
pub fn pad_shape(shape: &[usize], pads: &[i64], mode: &str) -> Result<Vec<usize>> {
    if mode != "constant" {
        return Err(Error::unsupported(&format!("Pad mode {mode}")));
    }
    let rank = shape.len();
    if pads.len() != 2 * rank {
        return Err(Error::shape(format!(
            "pad: pads len {} != 2*rank {rank}",
            pads.len()
        )));
    }
    let mut out_shape: Vec<usize> = Vec::with_capacity(rank);
    for d in 0..rank {
        let dim = shape[d] as i64 + pads[d] + pads[rank + d];
        if dim <= 0 {
            return Err(Error::shape(format!(
                "pad: axis {d} output dim {dim} <= 0 (shape {shape:?}, pads {pads:?})"
            )));
        }
        out_shape.push(dim as usize);
    }
    Ok(out_shape)
}

/// Concatenation layout: `depths` is the extent of every input along `axis`,
/// `outer`/`inner` the element counts around it.
pub struct ConcatPlan {
    pub out_shape: Vec<usize>,
    pub axis: usize,
    pub depths: Vec<usize>,
    pub outer: usize,
    pub inner: usize,
}

pub fn concat_plan(shapes: &[&[usize]], axis: i64) -> Result<ConcatPlan> {
    if shapes.is_empty() {
        return Err(Error::shape("concat: no inputs"));
    }
    let rank = shapes[0].len();
    let ax = norm_axis(axis, rank)?;
    let mut out_shape = shapes[0].to_vec();
    let mut depths = Vec::with_capacity(shapes.len());
    let mut out_depth = 0usize;
    let outer: usize = shapes[0][..ax].iter().product();
    let inner: usize = shapes[0][ax + 1..].iter().product();
    for s in shapes {
        if s.len() != rank {
            return Err(Error::shape("concat: rank mismatch"));
        }
        for d in 0..rank {
            if d != ax && s[d] != shapes[0][d] {
                return Err(Error::shape(format!("concat: dim {d} mismatch")));
            }
        }
        depths.push(s[ax]);
        out_depth += s[ax];
    }
    out_shape[ax] = out_depth;
    Ok(ConcatPlan {
        out_shape,
        axis: ax,
        depths,
        outer,
        inner,
    })
}

/// Gather output shape plus the flattened extents around `axis`.
pub struct GatherPlan {
    pub out_shape: Vec<usize>,
    pub axis: usize,
    pub dim: usize,
    pub outer: usize,
    pub inner: usize,
}

pub fn gather_plan(shape: &[usize], idx_shape: &[usize], axis: i64) -> Result<GatherPlan> {
    let ax = norm_axis(axis, shape.len())?;
    let mut out_shape = shape[..ax].to_vec();
    out_shape.extend_from_slice(idx_shape);
    out_shape.extend_from_slice(&shape[ax + 1..]);
    Ok(GatherPlan {
        out_shape,
        axis: ax,
        dim: shape[ax],
        outer: shape[..ax].iter().product(),
        inner: shape[ax + 1..].iter().product(),
    })
}

/// Normalize gather index values against `dim`, rejecting out-of-range ones.
pub fn gather_indices(indices: &[i64], dim: usize) -> Result<Vec<usize>> {
    let dim_i = dim as i64;
    let mut out = Vec::with_capacity(indices.len());
    for &ii in indices {
        let mut a = ii;
        if a < 0 {
            a += dim_i;
        }
        if a < 0 || a >= dim_i {
            return Err(Error::shape(format!(
                "gather: index {ii} out of range for dim {dim}"
            )));
        }
        out.push(a as usize);
    }
    Ok(out)
}

/// Validated permutation for `Transpose` (default: reverse the axes).
pub fn transpose_perm(perm: Option<&[i64]>, rank: usize) -> Result<Vec<usize>> {
    let perm: Vec<usize> = match perm {
        Some(p) => p
            .iter()
            .map(|&v| norm_axis(v, rank))
            .collect::<Result<Vec<_>>>()?,
        None => (0..rank).rev().collect(),
    };
    if perm.len() != rank {
        return Err(Error::shape(format!(
            "transpose: perm {perm:?} rank != {rank}"
        )));
    }
    let mut seen = vec![false; rank];
    for &p in &perm {
        if seen[p] {
            return Err(Error::shape(format!(
                "transpose: duplicated dim in perm {perm:?}"
            )));
        }
        seen[p] = true;
    }
    Ok(perm)
}
