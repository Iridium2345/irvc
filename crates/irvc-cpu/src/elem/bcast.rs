//! Broadcast binary dispatch: coalesced dims with SIMD inner kernels.

use irvc_backend::BinaryOp;
use irvc_core::{Result, broadcast_strides};

use crate::par::{PAR_MIN_ELEMS, par_parts, par_rows};
use crate::simd;

/// One coalesced broadcast dimension: output extent plus operand strides.
struct BcastDim {
    len: usize,
    a_stride: usize,
    b_stride: usize,
}

/// Elementwise binary operands shared by the broadcast dispatchers.
#[derive(Clone, Copy)]
pub(super) struct BinOperands<'a> {
    pub(super) op: BinaryOp,
    pub(super) a: &'a [f32],
    pub(super) b: &'a [f32],
}

/// Drop unit output dims and merge adjacent dims that stay contiguous in both
/// operands, so the innermost dim is the only one needing a vector kernel.
fn broadcast_plan(ast: &[usize], bst: &[usize], out_shape: &[usize]) -> Vec<BcastDim> {
    let mut plan: Vec<BcastDim> = Vec::new();
    for (d, &len) in out_shape.iter().enumerate() {
        if len <= 1 {
            continue;
        }
        if let Some(prev) = plan.last_mut()
            && prev.a_stride == ast[d] * len
            && prev.b_stride == bst[d] * len
        {
            prev.len *= len;
            prev.a_stride = ast[d];
            prev.b_stride = bst[d];
            continue;
        }
        plan.push(BcastDim {
            len,
            a_stride: ast[d],
            b_stride: bst[d],
        });
    }
    plan
}

fn dispatch_inner(
    bo: BinOperands<'_>,
    off: (usize, usize),
    stride: (usize, usize),
    out: &mut [f32],
) {
    let len = out.len();
    match (stride.0 == 1, stride.1 == 1) {
        (true, true) => simd::binary_apply(
            bo.op,
            &bo.a[off.0..off.0 + len],
            &bo.b[off.1..off.1 + len],
            out,
        ),
        (true, false) => simd::binary_scalar(bo.op, &bo.a[off.0..off.0 + len], bo.b[off.1], out),
        (false, true) => {
            simd::binary_scalar_left(bo.op, bo.a[off.0], &bo.b[off.1..off.1 + len], out)
        }
        (false, false) => out.fill(simd::scalar_binary(bo.op, bo.a[off.0], bo.b[off.1])),
    }
}

/// Operand offsets of row `row` across the outer (non-coalesced) dims.
fn row_offsets(dims: &[BcastDim], row: usize) -> (usize, usize) {
    let mut a = 0usize;
    let mut b = 0usize;
    let mut rem = row;
    for d in (0..dims.len()).rev() {
        let len = dims[d].len;
        let idx = rem % len;
        rem /= len;
        a += idx * dims[d].a_stride;
        b += idx * dims[d].b_stride;
    }
    (a, b)
}

fn run_single(bo: BinOperands<'_>, stride: (usize, usize), out: &mut [f32]) {
    match (stride.0 == 1, stride.1 == 1) {
        (true, true) => par_parts(out, |off, part| {
            let len = part.len();
            simd::binary_apply(bo.op, &bo.a[off..off + len], &bo.b[off..off + len], part);
        }),
        (true, false) => par_parts(out, |off, part| {
            let len = part.len();
            simd::binary_scalar(bo.op, &bo.a[off..off + len], bo.b[0], part);
        }),
        (false, true) => par_parts(out, |off, part| {
            let len = part.len();
            simd::binary_scalar_left(bo.op, bo.a[0], &bo.b[off..off + len], part);
        }),
        (false, false) => out.fill(simd::scalar_binary(bo.op, bo.a[0], bo.b[0])),
    }
}

fn run_rows(
    bo: BinOperands<'_>,
    outer: &[BcastDim],
    row_len: usize,
    stride: (usize, usize),
    out: &mut [f32],
) {
    let rows = out.len() / row_len;
    if out.len() < PAR_MIN_ELEMS {
        for row in 0..rows {
            let off = row_offsets(outer, row);
            let part = &mut out[row * row_len..(row + 1) * row_len];
            dispatch_inner(bo, off, stride, part);
        }
        return;
    }
    par_rows(out, row_len, |row, part| {
        let off = row_offsets(outer, row);
        dispatch_inner(bo, off, stride, part);
    });
}

pub(super) fn binary_broadcast(
    bo: BinOperands<'_>,
    a_shape: &[usize],
    b_shape: &[usize],
    out_shape: &[usize],
) -> Result<Vec<f32>> {
    let n: usize = out_shape.iter().product();
    let mut out = vec![0.0f32; n];
    if n == 0 {
        return Ok(out);
    }
    if a_shape == b_shape {
        par_parts(&mut out, |off, part| {
            let len = part.len();
            simd::binary_apply(bo.op, &bo.a[off..off + len], &bo.b[off..off + len], part);
        });
        return Ok(out);
    }
    let ast = broadcast_strides(a_shape, out_shape)?;
    let bst = broadcast_strides(b_shape, out_shape)?;
    let plan = broadcast_plan(&ast, &bst, out_shape);
    if plan.is_empty() {
        out.fill(simd::scalar_binary(bo.op, bo.a[0], bo.b[0]));
        return Ok(out);
    }
    let last = plan.last().expect("plan is non-empty");
    let stride = (last.a_stride, last.b_stride);
    // Dense operands broadcast over `out_shape`: the last kept dim's stride is
    // 1 when the operand participates and 0 when that dim is broadcast, because
    // every trailing unit output dim was dropped by `broadcast_plan`.
    debug_assert!(
        stride.0 <= 1 && stride.1 <= 1,
        "inner broadcast stride {stride:?} is not unit"
    );
    if n == last.len {
        run_single(bo, stride, &mut out);
    } else {
        run_rows(bo, &plan[..plan.len() - 1], last.len, stride, &mut out);
    }
    Ok(out)
}
