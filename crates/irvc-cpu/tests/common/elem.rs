//! Independent reference helpers shared by elementwise/reduce parity tests.

use irvc_backend::{BinaryOp, ReduceOp, UnaryOp};
use irvc_cpu::math;

pub fn lcg(seed: &mut u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((*seed >> 33) as u32 as f32) / (u32::MAX as f32);
        out.push(lo + unit * (hi - lo));
    }
    out
}

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn row_strides(shape: &[usize]) -> Vec<usize> {
    let mut st = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        st[d] = st[d + 1] * shape[d + 1];
    }
    st
}

/// Right-aligned broadcast strides computed independently of `irvc_core`.
fn naive_bcast_strides(shape: &[usize], out: &[usize]) -> Vec<usize> {
    let own = row_strides(shape);
    let off = out.len() - shape.len();
    (0..out.len())
        .map(|d| {
            if d < off || shape[d - off] == 1 {
                0
            } else {
                own[d - off]
            }
        })
        .collect()
}

/// Multi-index of flat position `i` in `shape`, computed by div/mod.
pub fn unflatten(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0usize; shape.len()];
    for d in (0..shape.len()).rev() {
        idx[d] = i % shape[d];
        i /= shape[d];
    }
    idx
}

pub fn dot_off(idx: &[usize], st: &[usize]) -> usize {
    idx.iter().zip(st).map(|(i, s)| i * s).sum()
}

pub fn ref_scalar_binary(op: BinaryOp, x: f32, y: f32) -> f32 {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        BinaryOp::Pow => math::powf(x, y),
        BinaryOp::Mod => x % y,
    }
}

pub fn ref_binary(op: BinaryOp, a: &[f32], asz: &[usize], b: &[f32], bsz: &[usize]) -> Vec<f32> {
    let out = irvc_core::broadcast_shape(asz, bsz).expect("test shapes broadcast");
    let ast = naive_bcast_strides(asz, &out);
    let bst = naive_bcast_strides(bsz, &out);
    (0..numel(&out))
        .map(|i| {
            let idx = unflatten(i, &out);
            ref_scalar_binary(op, a[dot_off(&idx, &ast)], b[dot_off(&idx, &bst)])
        })
        .collect()
}

pub fn ref_scalar_unary(op: UnaryOp, v: f32) -> f32 {
    match op {
        UnaryOp::Neg => -v,
        UnaryOp::Exp => math::expf(v),
        UnaryOp::Sqrt => v.sqrt(),
        UnaryOp::Erf => math::erff(v),
        UnaryOp::Tanh => math::tanhf(v),
        UnaryOp::Sigmoid => math::sigmoidf(v),
        UnaryOp::Relu => v.max(0.0),
        UnaryOp::LeakyRelu(a) => {
            if v >= 0.0 {
                v
            } else {
                a * v
            }
        }
        UnaryOp::Sin => math::sinf(v),
    }
}

pub fn assert_same(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: got {g}, want NaN");
            continue;
        }
        if w.is_infinite() {
            assert_eq!(g, w, "{what}[{i}]: got {g}, want {w}");
            continue;
        }
        let bound = tol * (1.0 + w.abs());
        assert!(
            (g - w).abs() <= bound,
            "{what}[{i}]: got {g}, want {w}, tol {bound}"
        );
    }
}

fn reduce_layout(shape: &[usize], axes: &[usize], keepdims: bool) -> (Vec<usize>, Vec<usize>) {
    let rank = shape.len();
    let mut is_red = vec![false; rank];
    for &a in axes {
        is_red[a] = true;
    }
    let mut kept = Vec::new();
    let mut out_shape = Vec::new();
    for d in 0..rank {
        if is_red[d] {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            kept.push(d);
            out_shape.push(shape[d]);
        }
    }
    (kept, out_shape)
}

pub fn ref_reduce(
    op: ReduceOp,
    x: &[f32],
    shape: &[usize],
    axes: &[usize],
    keepdims: bool,
) -> (Vec<usize>, Vec<f32>) {
    let (kept, out_shape) = reduce_layout(shape, axes, keepdims);
    let kept_shape: Vec<usize> = kept.iter().map(|&d| shape[d]).collect();
    let n_out = numel(&kept_shape).max(1);
    let mut sums = vec![0.0f64; n_out];
    let mut count = 0usize;
    for (i, &v) in x.iter().enumerate() {
        let idx = unflatten(i, shape);
        let k_idx: Vec<usize> = kept.iter().map(|&d| idx[d]).collect();
        let o = if kept_shape.is_empty() {
            0
        } else {
            dot_off(&k_idx, &row_strides(&kept_shape))
        };
        sums[o] += v as f64;
        count += 1;
    }
    let count = if axes.is_empty() {
        1
    } else {
        count / n_out.max(1)
    };
    let out: Vec<f32> = (0..n_out)
        .map(|o| {
            let v = if op == ReduceOp::Mean {
                sums[o] / count.max(1) as f64
            } else {
                sums[o]
            };
            v as f32
        })
        .collect();
    (out_shape, out)
}
