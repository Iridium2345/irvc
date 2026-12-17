//! Independent parity tests for host Where / Compare broadcasting.

use irvc_core::{Error, Tensor, TensorData};
use irvc_graph::host_tensor::{self, CmpOp};

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn row_strides(shape: &[usize]) -> Vec<usize> {
    let mut st = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        st[d] = st[d + 1] * shape[d + 1];
    }
    st
}

fn unflatten(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0usize; shape.len()];
    for d in (0..shape.len()).rev() {
        idx[d] = i % shape[d];
        i /= shape[d];
    }
    idx
}

fn bcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    (0..rank)
        .map(|d| {
            let da = if d + a.len() >= rank {
                a[d + a.len() - rank]
            } else {
                1
            };
            let db = if d + b.len() >= rank {
                b[d + b.len() - rank]
            } else {
                1
            };
            if da == 1 { db } else { da }
        })
        .collect()
}

fn bcast_off(idx: &[usize], shape: &[usize]) -> usize {
    let out_rank = idx.len();
    let off = out_rank - shape.len();
    let st = row_strides(shape);
    let mut s = 0usize;
    for d in 0..shape.len() {
        let oi = if shape[d] == 1 { 0 } else { idx[off + d] };
        s += oi * st[d];
    }
    s
}

fn ref_where(cond: &Tensor, x: &Tensor, y: &Tensor) -> Vec<f32> {
    let cvals = cond.as_bool().expect("bool cond");
    let xv = x.as_f32().expect("f32 x");
    let yv = y.as_f32().expect("f32 y");
    let out = bcast_shape(&bcast_shape(&cond.shape, &x.shape), &y.shape);
    (0..numel(&out))
        .map(|i| {
            let idx = unflatten(i, &out);
            if cvals[bcast_off(&idx, &cond.shape)] {
                xv[bcast_off(&idx, &x.shape)]
            } else {
                yv[bcast_off(&idx, &y.shape)]
            }
        })
        .collect()
}

fn check_where(csz: &[usize], xsz: &[usize], ysz: &[usize]) {
    let cond: Vec<bool> = (0..numel(csz)).map(|i| i % 3 == 0).collect();
    let xv: Vec<f32> = (0..numel(xsz)).map(|i| i as f32 * 0.5 - 3.0).collect();
    let yv: Vec<f32> = (0..numel(ysz)).map(|i| i as f32 * -0.25 + 7.0).collect();
    let cond = Tensor::new_bool(csz.to_vec(), cond).unwrap();
    let x = Tensor::new_f32(xsz.to_vec(), xv).unwrap();
    let y = Tensor::new_f32(ysz.to_vec(), yv).unwrap();
    let got = host_tensor::where_sel(&cond, &x, &y).unwrap();
    let want = ref_where(&cond, &x, &y);
    let what = format!("where {csz:?} / {xsz:?} / {ysz:?}");
    assert_eq!(got.as_f32().unwrap(), want.as_slice(), "{what}");
}

#[test]
fn where_parity() {
    let cases: &[(&[usize], &[usize], &[usize])] = &[
        (&[12, 1, 49], &[12, 1, 49], &[12, 49, 49]),
        (&[2, 1], &[2, 3], &[3]),
        (&[4], &[4], &[]),
        (&[], &[2, 3], &[3]),
        (&[2, 1, 3, 1], &[1, 3, 1], &[2, 1, 3, 4]),
    ];
    for (c, x, y) in cases {
        check_where(c, x, y);
    }
    let cond = Tensor::new_i64(vec![2], vec![0, 1]).unwrap();
    let x = Tensor::new_f32(vec![2], vec![1.0, 2.0]).unwrap();
    let y = Tensor::new_f32(vec![2], vec![3.0, 4.0]).unwrap();
    let got = host_tensor::where_sel(&cond, &x, &y).unwrap();
    assert_eq!(got.as_f32().unwrap(), &[3.0, 2.0]);
}

#[test]
fn where_errors() {
    let cond = Tensor::new_bool(vec![2], vec![true, false]).unwrap();
    let x = Tensor::new_f32(vec![2], vec![1.0, 2.0]).unwrap();
    let y = Tensor::new_i64(vec![2], vec![3, 4]).unwrap();
    assert!(matches!(
        host_tensor::where_sel(&cond, &x, &y),
        Err(Error::Shape(_))
    ));
    let bad = Tensor::new_f32(vec![3], vec![0.0; 3]).unwrap();
    assert!(matches!(
        host_tensor::where_sel(&cond, &x, &bad),
        Err(Error::Shape(_))
    ));
}

fn ref_compare(
    op: CmpOp,
    av: &[f32],
    bv: &[f32],
    asz: &[usize],
    bsz: &[usize],
) -> (Vec<usize>, Vec<bool>) {
    let out = bcast_shape(asz, bsz);
    let vals = (0..numel(&out))
        .map(|i| {
            let idx = unflatten(i, &out);
            let (x, y) = (av[bcast_off(&idx, asz)], bv[bcast_off(&idx, bsz)]);
            match op {
                CmpOp::Equal => x == y,
                CmpOp::Less => x < y,
                CmpOp::Greater => x > y,
            }
        })
        .collect();
    (out, vals)
}

#[test]
fn compare_parity() {
    let cases: &[(&[usize], &[usize])] = &[
        (&[12, 1, 49], &[12, 49, 49]),
        (&[2, 3], &[3]),
        (&[4], &[]),
        (&[2, 1, 3], &[4, 1]),
    ];
    for (asz, bsz) in cases {
        let av: Vec<f32> = (0..numel(asz)).map(|i| (i % 5) as f32 - 2.0).collect();
        let bv: Vec<f32> = (0..numel(bsz)).map(|i| (i % 4) as f32 - 1.0).collect();
        let a = Tensor::new_f32(asz.to_vec(), av.clone()).unwrap();
        let b = Tensor::new_f32(bsz.to_vec(), bv.clone()).unwrap();
        for op in [CmpOp::Equal, CmpOp::Less, CmpOp::Greater] {
            let got = host_tensor::compare(op, &a, &b).unwrap();
            let (want_shape, want) = ref_compare(op, &av, &bv, asz, bsz);
            assert_eq!(got.shape, want_shape, "compare {op:?} {asz:?}x{bsz:?}");
            assert_eq!(
                got.as_bool().unwrap(),
                want.as_slice(),
                "compare {op:?} {asz:?}x{bsz:?}"
            );
        }
    }
}

#[test]
fn compare_int_dtype() {
    let a = Tensor::new_i32(vec![2, 2], vec![1, 2, 3, 4]).unwrap();
    let b = Tensor::new_i32(vec![2], vec![2, 4]).unwrap();
    let got = host_tensor::compare(CmpOp::Less, &a, &b).unwrap();
    assert_eq!(got.data, TensorData::Bool(vec![true, true, false, false]));
}
