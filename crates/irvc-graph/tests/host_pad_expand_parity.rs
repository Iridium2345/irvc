//! Independent parity tests for host Pad / Expand.

mod common;

use common::{numel, ramp, row_strides, unflatten};
use irvc_core::{Error, Tensor, TensorData};
use irvc_graph::host_ops;

fn ref_pad<T: Copy>(src: &[T], shape: &[usize], pads: &[i64], fill: T) -> (Vec<usize>, Vec<T>) {
    let rank = shape.len();
    let out_shape: Vec<usize> = (0..rank)
        .map(|d| (shape[d] as i64 + pads[d] + pads[rank + d]) as usize)
        .collect();
    let ist = row_strides(shape);
    let total = numel(&out_shape);
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        let idx = unflatten(i, &out_shape);
        let mut off = 0usize;
        let mut inside = true;
        for d in 0..rank {
            let s = idx[d] as i64 - pads[d];
            if s < 0 || s as usize >= shape[d] {
                inside = false;
                break;
            }
            off += s as usize * ist[d];
        }
        out.push(if inside { src[off] } else { fill });
    }
    (out_shape, out)
}

fn check_pad(shape: &[usize], pads: &[i64], value: f32) {
    let x = Tensor::new_f32(shape.to_vec(), ramp(numel(shape))).unwrap();
    let got = host_ops::pad(&x, pads, "constant", value).unwrap();
    let (want_shape, want) = ref_pad(x.as_f32().unwrap(), shape, pads, value);
    assert_eq!(got.shape, want_shape, "pad {shape:?} pads={pads:?}: shape");
    assert_eq!(
        got.as_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "pad {shape:?} pads={pads:?}: values"
    );
}

#[test]
fn pad_parity() {
    let cases: &[(&[usize], &[i64], f32)] = &[
        (&[5], &[2, 1], 0.0),
        (&[3, 4], &[1, 0, 0, 2], 1.5),
        (&[2, 3, 4], &[1, 1, 1, 1, 1, 1], 0.0),
        (&[1, 2, 3, 4], &[0, 0, 1, 1, 0, 0, 2, 1], -2.0),
        (&[1, 16, 4, 6], &[0i64; 8], 0.0),
        (&[4, 5], &[-1, 2, 1, -2], 9.0),
        (&[3, 3, 2], &[0, 1, -1, 2, 0, 1], 0.25),
        (&[2, 2], &[0, 0, 0, 0], 7.0),
    ];
    for (shape, pads, value) in cases {
        check_pad(shape, pads, *value);
    }
}

#[test]
fn pad_dtypes() {
    let i = Tensor::new_i64(vec![2, 2], vec![1, 2, 3, 4]).unwrap();
    let p = host_ops::pad(&i, &[0, 1, 0, 1], "constant", 9.0).unwrap();
    assert_eq!(p.shape, vec![2, 4]);
    match &p.data {
        TensorData::I64(v) => assert_eq!(v, &vec![9, 1, 2, 9, 9, 3, 4, 9]),
        other => panic!("dtype changed: {other:?}"),
    }
    let u = Tensor::new_u8(vec![2], vec![5, 6]).unwrap();
    let p = host_ops::pad(&u, &[1, 0], "constant", 2.0).unwrap();
    assert_eq!(p.data, TensorData::U8(vec![2, 5, 6]));
    let b = Tensor::new_bool(vec![2], vec![true, false]).unwrap();
    let p = host_ops::pad(&b, &[0, 1], "constant", 1.0).unwrap();
    assert_eq!(p.data, TensorData::Bool(vec![true, false, true]));
}

#[test]
fn pad_errors() {
    let x = Tensor::new_f32(vec![2, 3], ramp(6)).unwrap();
    assert!(matches!(
        host_ops::pad(&x, &[0, 0, 0], "constant", 0.0),
        Err(Error::Shape(_))
    ));
    assert!(matches!(
        host_ops::pad(&x, &[0, 0, 0, 0], "reflect", 0.0),
        Err(Error::UnsupportedOp(_))
    ));
    assert!(matches!(
        host_ops::pad(&x, &[-2, 0, 0, 0], "constant", 0.0),
        Err(Error::Shape(_))
    ));
}

fn ref_expand<T: Copy>(src: &[T], shape: &[usize], target: &[usize]) -> Vec<T> {
    let out_rank = target.len();
    let off = out_rank - shape.len();
    let ist = row_strides(shape);
    (0..numel(target))
        .map(|i| {
            let idx = unflatten(i, target);
            let mut s = 0usize;
            for d in 0..shape.len() {
                let oi = if shape[d] == 1 { 0 } else { idx[off + d] };
                s += oi * ist[d];
            }
            src[s]
        })
        .collect()
}

#[test]
fn expand_parity() {
    let cases: &[(&[usize], &[i64])] = &[
        (&[12, 1, 49], &[1, 12, 1, 49]),
        (&[5], &[3, 5]),
        (&[1, 4], &[3, 2, 4]),
        (&[1], &[2, 3]),
        (&[2, 1], &[2, 4]),
        (&[3, 4], &[3, 4]),
        (&[2, 1, 3], &[2, 5, 3]),
    ];
    for (shape, target) in cases {
        let x = Tensor::new_f32(shape.to_vec(), ramp(numel(shape))).unwrap();
        let got = host_ops::expand(&x, target).unwrap();
        let tgt: Vec<usize> = target.iter().map(|&v| v as usize).collect();
        let want = ref_expand(x.as_f32().unwrap(), shape, &tgt);
        assert_eq!(got.shape, tgt, "expand {shape:?} -> {target:?}: shape");
        assert_eq!(
            got.as_f32().unwrap(),
            want.as_slice(),
            "expand {shape:?} -> {target:?}"
        );
    }
}

#[test]
fn expand_errors() {
    let x = Tensor::new_f32(vec![3], ramp(3)).unwrap();
    assert!(matches!(
        host_ops::expand(&x, &[2, 4]),
        Err(Error::Shape(_))
    ));
    assert!(matches!(
        host_ops::expand(&x, &[-1, 3]),
        Err(Error::Shape(_))
    ));
}
