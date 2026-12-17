//! Host `Where` and comparison ops with direct broadcast iteration.

use irvc_core::{Error, Result, Tensor, TensorData, broadcast_shape, broadcast_strides};

use super::CmpOp;

fn for_each3(
    shape: &[usize],
    cst: &[usize],
    xst: &[usize],
    yst: &[usize],
    mut f: impl FnMut(usize, usize, usize),
) {
    let total: usize = shape.iter().product();
    let rank = shape.len();
    let mut idx = vec![0usize; rank];
    let (mut ic, mut ix, mut iy) = (0usize, 0usize, 0usize);
    for _ in 0..total {
        f(ic, ix, iy);
        for d in (0..rank).rev() {
            idx[d] += 1;
            ic += cst[d];
            ix += xst[d];
            iy += yst[d];
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
            ic -= cst[d] * shape[d];
            ix -= xst[d] * shape[d];
            iy -= yst[d] * shape[d];
        }
    }
}

fn for_each2(shape: &[usize], ast: &[usize], bst: &[usize], mut f: impl FnMut(usize, usize)) {
    let total: usize = shape.iter().product();
    let rank = shape.len();
    let mut idx = vec![0usize; rank];
    let (mut ia, mut ib) = (0usize, 0usize);
    for _ in 0..total {
        f(ia, ib);
        for d in (0..rank).rev() {
            idx[d] += 1;
            ia += ast[d];
            ib += bst[d];
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
            ia -= ast[d] * shape[d];
            ib -= bst[d] * shape[d];
        }
    }
}

pub fn where_sel(cond: &Tensor, x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let cx = broadcast_shape(&cond.shape, &x.shape)?;
    let out_shape = broadcast_shape(&cx, &y.shape)?;
    let cst = broadcast_strides(&cond.shape, &out_shape)?;
    let xst = broadcast_strides(&x.shape, &out_shape)?;
    let yst = broadcast_strides(&y.shape, &out_shape)?;
    let cvals: Vec<bool> = match &cond.data {
        TensorData::Bool(v) => v.clone(),
        TensorData::I64(v) => v.iter().map(|&x| x != 0).collect(),
        TensorData::I32(v) => v.iter().map(|&x| x != 0).collect(),
        _ => return Err(Error::shape("where: condition must be bool or int")),
    };
    let total: usize = out_shape.iter().product();
    macro_rules! pick {
        ($variant:ident) => {{
            let TensorData::$variant(xv) = &x.data else {
                return Err(Error::shape("where: x/y dtype mismatch"));
            };
            let TensorData::$variant(yv) = &y.data else {
                return Err(Error::shape("where: x/y dtype mismatch"));
            };
            let mut out = Vec::with_capacity(total);
            for_each3(&out_shape, &cst, &xst, &yst, |ic, ix, iy| {
                out.push(if cvals[ic] { xv[ix] } else { yv[iy] });
            });
            Tensor {
                shape: out_shape.clone(),
                data: TensorData::$variant(out),
            }
        }};
    }
    Ok(match &x.data {
        TensorData::F32(_) => pick!(F32),
        TensorData::I64(_) => pick!(I64),
        TensorData::I32(_) => pick!(I32),
        TensorData::Bool(_) => pick!(Bool),
        TensorData::U8(_) => pick!(U8),
    })
}

fn cmp_apply(op: CmpOp, x: f32, y: f32) -> bool {
    match op {
        CmpOp::Equal => x == y,
        CmpOp::Less => x < y,
        CmpOp::Greater => x > y,
    }
}

pub fn compare(op: CmpOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let ast = broadcast_strides(&a.shape, &out_shape)?;
    let bst = broadcast_strides(&b.shape, &out_shape)?;
    let total: usize = out_shape.iter().product();
    let out: Vec<bool> = match (&a.data, &b.data) {
        (TensorData::F32(av), TensorData::F32(bv)) => {
            let mut out = Vec::with_capacity(total);
            for_each2(&out_shape, &ast, &bst, |ia, ib| {
                out.push(cmp_apply(op, av[ia], bv[ib]));
            });
            out
        }
        _ => {
            let av = a.to_i64_vec()?;
            let bv = b.to_i64_vec()?;
            let mut out = Vec::with_capacity(total);
            for_each2(&out_shape, &ast, &bst, |ia, ib| {
                out.push(match op {
                    CmpOp::Equal => av[ia] == bv[ib],
                    CmpOp::Less => av[ia] < bv[ib],
                    CmpOp::Greater => av[ia] > bv[ib],
                });
            });
            out
        }
    };
    Tensor::new_bool(out_shape, out)
}
