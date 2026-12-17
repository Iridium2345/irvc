//! Parity tests: each SIMD tier must match an independent scalar reference.

use irvc_backend::{BinaryOp, UnaryOp};

use super::*;

const LENGTHS: [usize; 13] = [0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 65, 257];
const BIN_OPS: [BinaryOp; 4] = [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div];
const UN_OPS: [UnaryOp; 4] = [
    UnaryOp::Neg,
    UnaryOp::Relu,
    UnaryOp::LeakyRelu(0.2),
    UnaryOp::LeakyRelu(0.01),
];

type DotKernel = unsafe fn(&[f32], &[f32]) -> f32;
type AxpyKernel = unsafe fn(&mut [f32], &[f32], f32);
type BinaryKernel = unsafe fn(BinaryOp, &[f32], &[f32], &mut [f32]);
type UnaryKernel = unsafe fn(UnaryOp, &[f32], &mut [f32]);

fn lcg(seed: &mut u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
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

fn inputs(n: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut s = seed;
    let a = lcg(&mut s, n, -2.0, 2.0);
    let b = lcg(&mut s, n, -2.0, 2.0);
    (a, b)
}

fn ref_binary(op: BinaryOp, a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| match op {
            BinaryOp::Add => x + y,
            BinaryOp::Sub => x - y,
            BinaryOp::Mul => x * y,
            BinaryOp::Div => x / y,
            _ => unreachable!("test only covers Add/Sub/Mul/Div"),
        })
        .collect()
}

fn ref_unary(op: UnaryOp, a: &[f32]) -> Vec<f32> {
    a.iter()
        .map(|&x| match op {
            UnaryOp::Neg => -x,
            UnaryOp::Relu => x.max(0.0),
            UnaryOp::LeakyRelu(alpha) => {
                if x >= 0.0 {
                    x
                } else {
                    alpha * x
                }
            }
            _ => unreachable!("test only covers Neg/Relu/LeakyRelu"),
        })
        .collect()
}

fn ref_dot(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut sum_abs = 0.0f64;
    for i in 0..a.len().min(b.len()) {
        let p = a[i] as f64 * b[i] as f64;
        sum += p;
        sum_abs += p.abs();
    }
    (sum, sum_abs)
}

fn assert_close(what: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{what}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        let tol = 1e-6 * (1.0 + e.abs());
        assert!(
            (g - e).abs() <= tol,
            "{what}[{i}]: got {g}, expected {e}, tol {tol}"
        );
    }
}

fn assert_exact(what: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{what}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            g.to_bits() == e.to_bits() || g == e,
            "{what}[{i}]: got {g}, expected {e}"
        );
    }
}

fn assert_dot_close(what: &str, got: f32, a: &[f32], b: &[f32]) {
    let (sum, sum_abs) = ref_dot(a, b);
    let tol = 1e-5 * (1.0 + sum_abs);
    assert!(
        (got as f64 - sum).abs() <= tol,
        "{what}: got {got}, expected {sum}, tol {tol}"
    );
}

fn assert_axpy_close(what: &str, y: &[f32], x: &[f32], a: f32, y0: &[f32]) {
    let expected: Vec<f32> = (0..y0.len()).map(|i| y0[i] + a * x[i]).collect();
    assert_close(what, y, &expected);
}

fn check_kernels(
    what: &str,
    dot_k: DotKernel,
    axpy_k: AxpyKernel,
    bin_k: BinaryKernel,
    un_k: UnaryKernel,
) {
    for n in LENGTHS {
        let (a, b) = inputs(n, 401 + n as u64);
        // SAFETY: callers pass kernels only after checking the required CPU feature.
        let d = unsafe { dot_k(&a, &b) };
        assert_dot_close(&format!("{what} dot n={n}"), d, &a, &b);
        let mut y = a.clone();
        unsafe { axpy_k(&mut y, &b, 0.5) };
        assert_axpy_close(&format!("{what} axpy n={n}"), &y, &b, 0.5, &a);
        for op in BIN_OPS {
            let mut out = vec![0.0f32; n];
            unsafe { bin_k(op, &a, &b, &mut out) };
            let expected = ref_binary(op, &a, &b);
            assert_exact(&format!("{what} binary {op:?} n={n}"), &out, &expected);
        }
        for op in UN_OPS {
            let mut out = vec![0.0f32; n];
            unsafe { un_k(op, &a, &mut out) };
            let expected = ref_unary(op, &a);
            assert_exact(&format!("{what} unary {op:?} n={n}"), &out, &expected);
        }
    }
}

#[test]
fn dispatch_parity() {
    for n in LENGTHS {
        let (a, b) = inputs(n, 11 + n as u64);
        assert_dot_close(&format!("dispatch dot n={n}"), dot(&a, &b), &a, &b);
        let mut y = a.clone();
        axpy(&mut y, &b, 0.37);
        assert_axpy_close(&format!("dispatch axpy n={n}"), &y, &b, 0.37, &a);
        for op in BIN_OPS {
            let mut out = vec![0.0f32; n];
            binary_apply(op, &a, &b, &mut out);
            let expected = ref_binary(op, &a, &b);
            assert_exact(&format!("dispatch binary {op:?} n={n}"), &out, &expected);
        }
        for op in UN_OPS {
            let mut out = vec![0.0f32; n];
            unary_apply(op, &a, &mut out);
            let expected = ref_unary(op, &a);
            assert_exact(&format!("dispatch unary {op:?} n={n}"), &out, &expected);
        }
    }
}

#[test]
fn avx512_tier_parity() {
    if !is_x86_feature_detected!("avx512f") {
        eprintln!("skip: avx512f unavailable");
        return;
    }
    check_kernels(
        "avx512",
        avx512::dot,
        avx512::axpy,
        avx512::binary,
        avx512::unary,
    );
}

#[test]
fn avx2_tier_parity() {
    if !is_x86_feature_detected!("avx2") {
        eprintln!("skip: avx2 unavailable");
        return;
    }
    check_kernels("avx2", avx2::dot, avx2::axpy, avx2::binary, avx2::unary);
}

#[test]
fn tiers_agree_on_same_input() {
    if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx2")) {
        eprintln!("skip: need avx512f and avx2");
        return;
    }
    for n in LENGTHS {
        let (a, b) = inputs(n, 613 + n as u64);
        // SAFETY: both CPU features checked above.
        let d512 = unsafe { avx512::dot(&a, &b) };
        let d256 = unsafe { avx2::dot(&a, &b) };
        let tol = 1e-4 * (1.0 + d512.abs());
        assert!(
            (d512 - d256).abs() <= tol,
            "dot tiers disagree n={n}: {d512} vs {d256}"
        );
        let mut y512 = a.clone();
        let mut y256 = a.clone();
        unsafe {
            avx512::axpy(&mut y512, &b, 0.5);
            avx2::axpy(&mut y256, &b, 0.5);
        }
        assert_close(&format!("axpy tiers n={n}"), &y256, &y512);
        for op in BIN_OPS {
            let (mut o512, mut o256) = (vec![0.0f32; n], vec![0.0f32; n]);
            unsafe {
                avx512::binary(op, &a, &b, &mut o512);
                avx2::binary(op, &a, &b, &mut o256);
            }
            assert_exact(&format!("binary tiers {op:?} n={n}"), &o256, &o512);
        }
        for op in UN_OPS {
            let (mut o512, mut o256) = (vec![0.0f32; n], vec![0.0f32; n]);
            unsafe {
                avx512::unary(op, &a, &mut o512);
                avx2::unary(op, &a, &mut o256);
            }
            assert_exact(&format!("unary tiers {op:?} n={n}"), &o256, &o512);
        }
    }
}

/// On an AVX-512 host the dispatcher must take the AVX-512 dot kernel, whose
/// FMA reduction differs from scalar and AVX2.
#[test]
fn dispatch_prefers_avx512() {
    if !is_x86_feature_detected!("avx512f") {
        eprintln!("skip: avx512f unavailable");
        return;
    }
    let (a, b) = inputs(257, 907);
    // SAFETY: avx512f checked above.
    let kernel = unsafe { avx512::dot(&a, &b) };
    let (got, want) = (dot(&a, &b).to_bits(), kernel.to_bits());
    assert_eq!(got, want, "dispatch must prefer avx512");
}
