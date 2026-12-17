//! Independent parity tests for CPU unary elementwise kernels.

mod common;

use common::elem::{assert_same, lcg, ref_scalar_unary};
use irvc_backend::UnaryOp;
use irvc_core::{Error, Tensor};
use irvc_cpu::elem;

fn check_unary_case(op: UnaryOp, values: &[f32]) {
    let x = Tensor::new_f32(vec![values.len()], values.to_vec()).unwrap();
    let got = elem::unary(op, &x).unwrap();
    let want: Vec<f32> = values.iter().map(|&v| ref_scalar_unary(op, v)).collect();
    let tol = if matches!(op, UnaryOp::Neg | UnaryOp::Relu | UnaryOp::LeakyRelu(_)) {
        0.0
    } else {
        1e-6
    };
    assert_same(
        &format!("unary {op:?} n={}", values.len()),
        got.as_f32().unwrap(),
        &want,
        tol,
    );
    let again = elem::unary(op, &x).unwrap();
    assert_eq!(
        again
            .as_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        got.as_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "unary {op:?}: not deterministic"
    );
}

#[test]
fn unary_parity() {
    let ops = [
        UnaryOp::Neg,
        UnaryOp::Exp,
        UnaryOp::Sqrt,
        UnaryOp::Erf,
        UnaryOp::Tanh,
        UnaryOp::Sigmoid,
        UnaryOp::Relu,
        UnaryOp::LeakyRelu(0.1),
        UnaryOp::Sin,
    ];
    for len in [0usize, 1, 7, 15, 16, 17, 31, 33, 129, 257] {
        let mut seed = 0x1234_5678_u64 + len as u64;
        let vals = lcg(&mut seed, len, -3.0, 3.0);
        for op in ops {
            check_unary_case(op, &vals);
        }
    }
    let base = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1000.0,
        -88.5,
        1e-8,
        0.0,
        -1e-8,
        88.5,
        1000.0,
    ];
    let specials = base.repeat(4);
    for op in ops {
        check_unary_case(op, &specials);
    }
    let mut seed = 0x55aa_1234_u64;
    let big = lcg(&mut seed, 300_000, -3.0, 3.0);
    for op in [UnaryOp::Erf, UnaryOp::Exp, UnaryOp::Sqrt, UnaryOp::Relu] {
        let positive: Vec<f32> = big.iter().map(|v| v.abs()).collect();
        check_unary_case(op, &positive);
    }
}

#[test]
fn unary_rejects_non_f32() {
    let t = Tensor::new_i64(vec![3], vec![1, 2, 3]).unwrap();
    assert!(matches!(
        elem::unary(UnaryOp::Relu, &t),
        Err(Error::Shape(_))
    ));
}
