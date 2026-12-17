//! Independent parity tests for host Transpose.

mod common;

use common::{numel, ramp, row_strides, unflatten};
use irvc_core::{Error, Tensor, TensorData};
use irvc_graph::host_ops;

fn ref_transpose<T: Copy>(src: &[T], shape: &[usize], perm: &[usize]) -> (Vec<usize>, Vec<T>) {
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let ist = row_strides(shape);
    let total = numel(&out_shape);
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        let idx = unflatten(i, &out_shape);
        let off: usize = (0..shape.len()).map(|d| idx[d] * ist[perm[d]]).sum();
        out.push(src[off]);
    }
    (out_shape, out)
}

fn check_transpose(shape: &[usize], perm: &[i64]) {
    let x = Tensor::new_f32(shape.to_vec(), ramp(numel(shape))).unwrap();
    let got = host_ops::transpose(&x, Some(perm)).unwrap();
    let p: Vec<usize> = perm
        .iter()
        .map(|&v| {
            if v < 0 {
                (v + shape.len() as i64) as usize
            } else {
                v as usize
            }
        })
        .collect();
    let (want_shape, want) = ref_transpose(x.as_f32().unwrap(), shape, &p);
    assert_eq!(
        got.shape, want_shape,
        "transpose {shape:?} perm={perm:?}: shape"
    );
    assert_eq!(
        got.as_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "transpose {shape:?} perm={perm:?}: values"
    );
}

#[test]
fn transpose_parity() {
    let cases: &[(&[usize], &[i64])] = &[
        (&[5], &[0]),
        (&[3, 4], &[1, 0]),
        (&[3, 4], &[-1, -2]),
        (&[2, 3, 4], &[1, 0, 2]),
        (&[2, 3, 4], &[0, 2, 1]),
        (&[2, 3, 4], &[1, 2, 0]),
        (&[2, 3, 4], &[2, 0, 1]),
        (&[2, 1, 3, 4], &[0, 2, 1, 3]),
        (&[2, 2, 3, 2], &[3, 1, 0, 2]),
        (&[8, 16, 32], &[1, 0, 2]),
        (&[49, 12, 64], &[1, 0, 2]),
        (&[12, 49, 64], &[0, 2, 1]),
    ];
    for (shape, perm) in cases {
        check_transpose(shape, perm);
    }
    let x = Tensor::new_f32(vec![3, 4, 5], ramp(60)).unwrap();
    let got = host_ops::transpose(&x, None).unwrap();
    assert_eq!(got.shape, vec![5, 4, 3]);
    let (_, want) = ref_transpose(x.as_f32().unwrap(), &[3, 4, 5], &[2, 1, 0]);
    assert_eq!(got.as_f32().unwrap(), want.as_slice());
}

#[test]
fn transpose_dtypes() {
    let i = Tensor::new_i64(vec![2, 3], vec![1, 2, 3, 4, 5, 6]).unwrap();
    let t = host_ops::transpose(&i, Some(&[1, 0])).unwrap();
    match &t.data {
        TensorData::I64(v) => assert_eq!(v, &vec![1, 4, 2, 5, 3, 6]),
        other => panic!("dtype changed: {other:?}"),
    }
    let u = Tensor::new_u8(vec![2, 2], vec![1, 2, 3, 4]).unwrap();
    let t = host_ops::transpose(&u, Some(&[1, 0])).unwrap();
    assert_eq!(t.data, TensorData::U8(vec![1, 3, 2, 4]));
    let b = Tensor::new_bool(vec![2, 2], vec![true, false, false, true]).unwrap();
    let t = host_ops::transpose(&b, Some(&[1, 0])).unwrap();
    assert_eq!(t.data, TensorData::Bool(vec![true, false, false, true]));
}

#[test]
fn transpose_errors() {
    let x = Tensor::new_f32(vec![2, 3, 4], ramp(24)).unwrap();
    assert!(matches!(
        host_ops::transpose(&x, Some(&[0, 0, 1])),
        Err(Error::Shape(_))
    ));
    assert!(matches!(
        host_ops::transpose(&x, Some(&[0, 1])),
        Err(Error::Shape(_))
    ));
    assert!(matches!(
        host_ops::transpose(&x, Some(&[0, 1, 5])),
        Err(Error::Shape(_))
    ));
}
