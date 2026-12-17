//! Parity tests for the extended (transcendental / scalar-binary) SIMD kernels.

use irvc_backend::UnaryOp;

use super::*;

const EXT_UN_OPS: [UnaryOp; 9] = [
    UnaryOp::Neg,
    UnaryOp::Exp,
    UnaryOp::Sqrt,
    UnaryOp::Erf,
    UnaryOp::Tanh,
    UnaryOp::Sigmoid,
    UnaryOp::Relu,
    UnaryOp::LeakyRelu(0.2),
    UnaryOp::Sin,
];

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

fn assert_unary_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{what}[{i}]: got {g}, want NaN");
            continue;
        }
        if w.is_infinite() {
            assert!(g == w, "{what}[{i}]: got {g}, want {w}");
            continue;
        }
        let bound = tol * (1.0 + w.abs());
        assert!(
            (g - w).abs() <= bound,
            "{what}[{i}]: got {g}, want {w}, tol {bound}"
        );
    }
}

fn check_unary_tier(what: &str, un_k: unsafe fn(UnaryOp, &[f32], &mut [f32])) {
    for n in [0usize, 1, 7, 15, 16, 17, 31, 33, 65, 257] {
        let mut seed = 5_181 + n as u64;
        let a = lcg(&mut seed, n, -3.0, 3.0);
        for op in EXT_UN_OPS {
            let mut out = vec![0.0f32; n];
            let want: Vec<f32> = a.iter().map(|&v| scalar_unary(op, v)).collect();
            // SAFETY: caller checked the required CPU feature.
            unsafe { un_k(op, &a, &mut out) };
            let tol = if matches!(
                op,
                UnaryOp::Neg | UnaryOp::Relu | UnaryOp::LeakyRelu(_) | UnaryOp::Sqrt
            ) {
                0.0
            } else {
                1e-6
            };
            assert_unary_close(&format!("{what} {op:?} n={n}"), &out, &want, tol);
        }
    }
    let base = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1000.0,
        -88.5,
        -44.5,
        0.0,
        44.5,
        88.5,
        1000.0,
    ];
    let specials = base.repeat(4);
    for op in EXT_UN_OPS {
        let mut out = vec![0.0f32; specials.len()];
        let want: Vec<f32> = specials.iter().map(|&v| scalar_unary(op, v)).collect();
        // SAFETY: caller checked the required CPU feature.
        unsafe { un_k(op, &specials, &mut out) };
        assert_unary_close(&format!("{what} {op:?} specials"), &out, &want, 1e-6);
    }
}

#[test]
fn avx512_unary_ext_parity() {
    if !is_x86_feature_detected!("avx512f") {
        eprintln!("skip: avx512f unavailable");
        return;
    }
    check_unary_tier("avx512", avx512::unary);
}

#[test]
fn avx2_unary_ext_parity() {
    if !is_x86_feature_detected!("avx2") {
        eprintln!("skip: avx2 unavailable");
        return;
    }
    check_unary_tier("avx2", avx2::unary);
}

#[test]
fn dispatch_unary_ext_parity() {
    for n in [0usize, 15, 16, 17, 31, 33, 257] {
        let mut seed = 7_733 + n as u64;
        let a = lcg(&mut seed, n, -3.0, 3.0);
        for op in EXT_UN_OPS {
            let mut out = vec![0.0f32; n];
            unary_apply(op, &a, &mut out);
            let want: Vec<f32> = a.iter().map(|&v| scalar_unary(op, v)).collect();
            assert_unary_close(&format!("dispatch {op:?} n={n}"), &out, &want, 1e-6);
        }
    }
}

#[test]
fn tiers_agree_transcendental() {
    if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx2")) {
        eprintln!("skip: need avx512f and avx2");
        return;
    }
    let mut seed = 9_117;
    let a = lcg(&mut seed, 259, -3.0, 3.0);
    for op in EXT_UN_OPS {
        let (mut o512, mut o256) = (vec![0.0f32; a.len()], vec![0.0f32; a.len()]);
        // SAFETY: both CPU features checked above.
        unsafe {
            avx512::unary(op, &a, &mut o512);
            avx2::unary(op, &a, &mut o256);
        }
        assert_unary_close(&format!("tiers {op:?}"), &o256, &o512, 1e-6);
    }
}

#[test]
fn scalar_binary_ops_parity() {
    let ops = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Mod,
    ];
    let scalars = [0.5f32, 1.0, 2.0, 0.75, 1.5, 2.5];
    for n in [0usize, 1, 7, 15, 16, 17, 31, 129] {
        let mut seed = 1_337 + n as u64;
        let a = lcg(&mut seed, n, 0.25, 2.5);
        for op in ops {
            for &s in &scalars {
                let (mut rhs, mut lhs) = (vec![0.0f32; n], vec![0.0f32; n]);
                binary_scalar(op, &a, s, &mut rhs);
                binary_scalar_left(op, s, &a, &mut lhs);
                for i in 0..n {
                    let want_r = scalar_binary(op, a[i], s);
                    let want_l = scalar_binary(op, s, a[i]);
                    let tol = 1e-6 * (1.0 + want_r.abs());
                    assert!((rhs[i] - want_r).abs() <= tol, "rhs {op:?} s={s} i={i}");
                    let tol = 1e-6 * (1.0 + want_l.abs());
                    assert!((lhs[i] - want_l).abs() <= tol, "lhs {op:?} s={s} i={i}");
                }
            }
        }
    }
}

#[test]
fn sum_parity() {
    for n in [0usize, 1, 7, 15, 16, 17, 31, 33, 65, 257, 4096] {
        let mut seed = 2_024 + n as u64;
        let a = lcg(&mut seed, n, -2.0, 2.0);
        let want: f64 = a.iter().map(|&v| v as f64).sum();
        let abs: f64 = a.iter().map(|&v| (v as f64).abs()).sum();
        let got = sum(&a) as f64;
        let tol = 1e-5 * (1.0 + abs);
        assert!(
            (got - want).abs() <= tol,
            "sum n={n}: got {got}, want {want}"
        );
    }
}
