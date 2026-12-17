//! Independent parity tests for CPU reduction kernels.

mod common;

use common::elem::{assert_same, lcg, numel, ref_reduce};
use irvc_backend::ReduceOp;
use irvc_core::{Error, Tensor};
use irvc_cpu::elem;

fn check_reduce(op: ReduceOp, shape: &[usize], axes: &[usize], keepdims: bool) {
    let mut seed = 0xabcd_0123_u64 ^ (numel(shape) as u64) ^ (axes.len() as u64 * 7);
    let vals = lcg(&mut seed, numel(shape), -1.5, 1.5);
    let x = Tensor::new_f32(shape.to_vec(), vals.clone()).unwrap();
    let got = elem::reduce(op, &x, axes, keepdims).unwrap();
    let (want_shape, want) = ref_reduce(op, &vals, shape, axes, keepdims);
    let what = format!("reduce {op:?} {shape:?} axes={axes:?} keepdims={keepdims}");
    assert_eq!(got.shape, want_shape, "{what}: shape");
    let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1.0);
    assert_same(&what, got.as_f32().unwrap(), &want, 1e-5 * scale);
    let again = elem::reduce(op, &x, axes, keepdims).unwrap();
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
fn reduce_parity() {
    let cases: &[(&[usize], &[usize])] = &[
        (&[49, 1, 768], &[2]),
        (&[1, 512, 50], &[1, 2]),
        (&[3, 4, 5], &[1]),
        (&[3, 4, 5], &[0, 2]),
        (&[2, 3, 4], &[0, 1, 2]),
        (&[5, 7], &[0]),
        (&[4, 6], &[]),
    ];
    for (shape, axes) in cases {
        for op in [ReduceOp::Sum, ReduceOp::Mean] {
            for keepdims in [true, false] {
                check_reduce(op, shape, axes, keepdims);
            }
        }
    }
    check_reduce(ReduceOp::Mean, &[2, 150_000], &[1], true);
}

#[test]
fn reduce_axis_error() {
    let x = Tensor::new_f32(vec![2, 2], vec![0.0; 4]).unwrap();
    assert!(matches!(
        elem::reduce(ReduceOp::Sum, &x, &[2], true),
        Err(Error::Shape(_))
    ));
}
