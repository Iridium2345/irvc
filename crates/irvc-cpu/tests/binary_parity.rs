//! Independent parity tests for CPU binary broadcast kernels.

mod common;

use common::elem::{assert_same, lcg, numel, ref_binary};
use irvc_backend::BinaryOp;
use irvc_core::{Error, Tensor};
use irvc_cpu::elem;

fn check_binary_case(op: BinaryOp, asz: &[usize], bsz: &[usize]) {
    let mut seed = 0x9e37_79b9_u64 ^ (op as u64) ^ (numel(asz) as u64 * 31 + bsz.len() as u64);
    let av = lcg(&mut seed, numel(asz), -2.0, 2.0);
    let bv = lcg(&mut seed, numel(bsz), 0.25, 2.0);
    let a = Tensor::new_f32(asz.to_vec(), av).unwrap();
    let b = Tensor::new_f32(bsz.to_vec(), bv).unwrap();
    let got = elem::binary(op, &a, &b).unwrap();
    let want = ref_binary(op, a.as_f32().unwrap(), asz, b.as_f32().unwrap(), bsz);
    let what = format!("binary {op:?} {asz:?}x{bsz:?}");
    let exact = matches!(
        op,
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
    );
    assert_same(
        &what,
        got.as_f32().unwrap(),
        &want,
        if exact { 0.0 } else { 1e-5 },
    );
    let again = elem::binary(op, &a, &b).unwrap();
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
        "{what}: not deterministic"
    );
}

#[test]
fn binary_broadcast_parity() {
    let cases: &[(&[usize], &[usize])] = &[
        (&[5], &[5]),
        (&[3, 4, 5], &[5]),
        (&[3, 4, 5], &[4, 1]),
        (&[3, 4, 5], &[3, 1, 5]),
        (&[2, 1, 4, 5], &[1, 3, 1, 5]),
        (&[4, 1, 7], &[4, 1, 1]),
        (&[1], &[2, 3]),
        (&[], &[2, 3]),
        (&[5], &[]),
        (&[2, 1, 3, 1], &[1, 4, 1, 6]),
    ];
    let ops = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Mod,
    ];
    for (asz, bsz) in cases {
        for op in ops {
            check_binary_case(op, asz, bsz);
        }
    }
}

#[test]
fn binary_parallel_broadcast_parity() {
    // Sizes above `PAR_MIN_ELEMS` (1 << 18) exercise the parallel paths.
    for (asz, bsz) in [
        (&[3usize, 100_000][..], &[100_000usize][..]),
        (&[3usize, 100_000][..], &[1usize][..]),
    ] {
        for op in [BinaryOp::Add, BinaryOp::Mul, BinaryOp::Div] {
            check_binary_case(op, asz, bsz);
        }
    }
}

#[test]
fn binary_shape_error() {
    let a = Tensor::new_f32(vec![2, 3], vec![0.0; 6]).unwrap();
    let b = Tensor::new_f32(vec![4], vec![0.0; 4]).unwrap();
    assert!(matches!(
        elem::binary(BinaryOp::Add, &a, &b),
        Err(Error::Shape(_))
    ));
}
