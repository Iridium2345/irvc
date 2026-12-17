//! Host tensor math ops (ints, comparisons, casts, range, where, cumsum, scatter).

use irvc_core::{
    Error, MultiIndex, Result, Tensor, TensorData, broadcast_shape, broadcast_strides, flat_index,
    strides,
};

use crate::host_ops::norm_axis;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Equal,
    Less,
    Greater,
}

pub fn cast(t: &Tensor, to: i64) -> Result<Tensor> {
    let shape = t.shape.clone();
    let out = match to {
        1 => {
            let v: Vec<f32> = match &t.data {
                TensorData::F32(_) => return Ok(t.clone()),
                TensorData::I64(v) => v.iter().map(|&x| x as f32).collect(),
                TensorData::I32(v) => v.iter().map(|&x| x as f32).collect(),
                TensorData::Bool(v) => v.iter().map(|&x| f32::from(x)).collect(),
                TensorData::U8(v) => v.iter().map(|&x| x as f32).collect(),
            };
            TensorData::F32(v)
        }
        6 => {
            let v: Vec<i32> = match &t.data {
                TensorData::F32(v) => v.iter().map(|&x| x as i32).collect(),
                TensorData::I64(v) => v.iter().map(|&x| x as i32).collect(),
                TensorData::I32(_) => return Ok(t.clone()),
                TensorData::Bool(v) => v.iter().map(|&x| i32::from(x)).collect(),
                TensorData::U8(v) => v.iter().map(|&x| x as i32).collect(),
            };
            TensorData::I32(v)
        }
        7 => {
            let v: Vec<i64> = match &t.data {
                TensorData::F32(v) => v.iter().map(|&x| x as i64).collect(),
                TensorData::I64(_) => return Ok(t.clone()),
                TensorData::I32(v) => v.iter().map(|&x| x as i64).collect(),
                TensorData::Bool(v) => v.iter().map(|&x| i64::from(x)).collect(),
                TensorData::U8(v) => v.iter().map(|&x| x as i64).collect(),
            };
            TensorData::I64(v)
        }
        9 => {
            let v: Vec<bool> = match &t.data {
                TensorData::F32(v) => v.iter().map(|&x| x != 0.0).collect(),
                TensorData::I64(v) => v.iter().map(|&x| x != 0).collect(),
                TensorData::I32(v) => v.iter().map(|&x| x != 0).collect(),
                TensorData::Bool(_) => return Ok(t.clone()),
                TensorData::U8(v) => v.iter().map(|&x| x != 0).collect(),
            };
            TensorData::Bool(v)
        }
        other => return Err(Error::unsupported(&format!("Cast to ({other})"))),
    };
    Ok(Tensor { shape, data: out })
}

fn int_scalar(t: &Tensor) -> Result<i64> {
    let v = t.to_i64_vec()?;
    v.first()
        .copied()
        .ok_or_else(|| Error::shape("expected scalar int tensor"))
}

pub fn range(start: &Tensor, limit: &Tensor, delta: &Tensor) -> Result<Tensor> {
    match (&start.data, &limit.data, &delta.data) {
        (TensorData::F32(s), TensorData::F32(l), TensorData::F32(d)) => {
            let (s, l, d) = (s[0], l[0], d[0]);
            if d == 0.0 {
                return Err(Error::params("Range: delta is 0"));
            }
            let n = ((l - s) / d).ceil().max(0.0) as usize;
            let vals: Vec<f32> = (0..n).map(|i| s + i as f32 * d).collect();
            Tensor::new_f32(vec![n], vals)
        }
        _ => {
            let s = int_scalar(start)?;
            let l = int_scalar(limit)?;
            let d = int_scalar(delta)?;
            if d == 0 {
                return Err(Error::params("Range: delta is 0"));
            }
            let n = if d > 0 {
                if l <= s {
                    0
                } else {
                    ((l - s + d - 1) / d) as usize
                }
            } else if l >= s {
                0
            } else {
                ((s - l + (-d) - 1) / (-d)) as usize
            };
            let vals: Vec<i64> = (0..n).map(|i| s + i as i64 * d).collect();
            if matches!(start.data, TensorData::I32(_)) {
                Tensor::new_i32(vec![n], vals.iter().map(|&v| v as i32).collect())
            } else {
                Tensor::new_i64(vec![n], vals)
            }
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
    let mut map_c = Vec::with_capacity(total);
    let mut map_x = Vec::with_capacity(total);
    let mut map_y = Vec::with_capacity(total);
    for idx in MultiIndex::new(&out_shape) {
        map_c.push(flat_index(&idx, &cst));
        map_x.push(flat_index(&idx, &xst));
        map_y.push(flat_index(&idx, &yst));
    }
    macro_rules! pick {
        ($variant:ident) => {{
            let TensorData::$variant(xv) = &x.data else {
                return Err(Error::shape("where: x/y dtype mismatch"));
            };
            let TensorData::$variant(yv) = &y.data else {
                return Err(Error::shape("where: x/y dtype mismatch"));
            };
            let out: Vec<_> = (0..total)
                .map(|i| {
                    if cvals[map_c[i]] {
                        xv[map_x[i]]
                    } else {
                        yv[map_y[i]]
                    }
                })
                .collect();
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

pub fn compare(op: CmpOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let ast = broadcast_strides(&a.shape, &out_shape)?;
    let bst = broadcast_strides(&b.shape, &out_shape)?;
    let total: usize = out_shape.iter().product();
    let mut map_a = Vec::with_capacity(total);
    let mut map_b = Vec::with_capacity(total);
    for idx in MultiIndex::new(&out_shape) {
        map_a.push(flat_index(&idx, &ast));
        map_b.push(flat_index(&idx, &bst));
    }
    let out: Vec<bool> = match (&a.data, &b.data) {
        (TensorData::F32(av), TensorData::F32(bv)) => (0..total)
            .map(|i| {
                let (x, y) = (av[map_a[i]], bv[map_b[i]]);
                match op {
                    CmpOp::Equal => x == y,
                    CmpOp::Less => x < y,
                    CmpOp::Greater => x > y,
                }
            })
            .collect(),
        _ => {
            let av = a.to_i64_vec()?;
            let bv = b.to_i64_vec()?;
            (0..total)
                .map(|i| {
                    let (x, y) = (av[map_a[i]], bv[map_b[i]]);
                    match op {
                        CmpOp::Equal => x == y,
                        CmpOp::Less => x < y,
                        CmpOp::Greater => x > y,
                    }
                })
                .collect()
        }
    };
    Tensor::new_bool(out_shape, out)
}

/// Integer binary ops (Add/Sub/Mul/Div/Mod/Pow) with ONNX broadcast.
pub fn int_binary(op: &str, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let ast = broadcast_strides(&a.shape, &out_shape)?;
    let bst = broadcast_strides(&b.shape, &out_shape)?;
    let total: usize = out_shape.iter().product();
    let av = a.to_i64_vec()?;
    let bv = b.to_i64_vec()?;
    let mut out = Vec::with_capacity(total);
    for idx in MultiIndex::new(&out_shape) {
        let x = av[flat_index(&idx, &ast)];
        let y = bv[flat_index(&idx, &bst)];
        let v = match op {
            "Add" => x + y,
            "Sub" => x - y,
            "Mul" => x * y,
            "Div" => {
                if y == 0 {
                    return Err(Error::inference("integer Div by zero"));
                }
                x / y
            }
            "Mod" => {
                if y == 0 {
                    return Err(Error::inference("integer Mod by zero"));
                }
                x % y
            }
            "Pow" => {
                if y < 0 {
                    return Err(Error::unsupported("Pow with negative integer exponent"));
                }
                x.pow(y as u32)
            }
            other => return Err(Error::unsupported(other)),
        };
        out.push(v);
    }
    if matches!(a.data, TensorData::I32(_)) {
        Tensor::new_i32(out_shape, out.iter().map(|&v| v as i32).collect())
    } else {
        Tensor::new_i64(out_shape, out)
    }
}

fn cumsum_accumulate<T: Copy + Default + std::ops::Add<Output = T> + PartialEq>(
    src: &[T],
    out: &mut [T],
    outer: usize,
    depth: usize,
    inner: usize,
    exclusive: bool,
    reverse: bool,
) {
    let zero = T::default();
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = zero;
            for step in 0..depth {
                let d = if reverse { depth - 1 - step } else { step };
                let idx = (o * depth + d) * inner + i;
                if exclusive {
                    out[idx] = acc;
                    acc = acc + src[idx];
                } else {
                    acc = acc + src[idx];
                    out[idx] = acc;
                }
            }
        }
    }
    let _ = zero;
}

pub fn cumsum(t: &Tensor, axis: i64, exclusive: bool, reverse: bool) -> Result<Tensor> {
    let rank = t.rank();
    let ax = norm_axis(axis, rank)?;
    let outer: usize = t.shape[..ax].iter().product();
    let depth = t.shape[ax];
    let inner: usize = t.shape[ax + 1..].iter().product();
    let data = match &t.data {
        TensorData::F32(v) => {
            let mut out = vec![0.0f32; v.len()];
            cumsum_accumulate(v, &mut out, outer, depth, inner, exclusive, reverse);
            TensorData::F32(out)
        }
        TensorData::I64(v) => {
            let mut out = vec![0i64; v.len()];
            cumsum_accumulate(v, &mut out, outer, depth, inner, exclusive, reverse);
            TensorData::I64(out)
        }
        other => {
            return Err(Error::unsupported(&format!(
                "CumSum dtype {}",
                other.dtype().name()
            )));
        }
    };
    Ok(Tensor {
        shape: t.shape.clone(),
        data,
    })
}

pub fn scatter_nd(data: &Tensor, indices: &Tensor, updates: &Tensor) -> Result<Tensor> {
    let idims = &indices.shape;
    if idims.is_empty() {
        return Err(Error::shape("scatter_nd: indices need rank >= 1"));
    }
    let k = *idims.last().unwrap();
    let prefix: usize = idims[..idims.len() - 1].iter().product();
    if k > data.rank() {
        return Err(Error::shape("scatter_nd: k > data rank"));
    }
    let slice_len: usize = data.shape[k..].iter().product();
    if updates.numel() != prefix * slice_len {
        return Err(Error::shape(format!(
            "scatter_nd: updates numel {} != expected {}",
            updates.numel(),
            prefix * slice_len
        )));
    }
    let idx = indices.to_i64_vec()?;
    let dstrides = strides(&data.shape);
    match (&data.data, &updates.data) {
        (TensorData::F32(dv), TensorData::F32(uv)) => {
            let mut out = dv.clone();
            for r in 0..prefix {
                let mut base = 0usize;
                for j in 0..k {
                    let mut v = idx[r * k + j];
                    let dim = data.shape[j] as i64;
                    if v < 0 {
                        v += dim;
                    }
                    if v < 0 || v >= dim {
                        return Err(Error::shape(format!("scatter_nd: index {v} out of range")));
                    }
                    base += v as usize * dstrides[j];
                }
                let src = &uv[r * slice_len..(r + 1) * slice_len];
                out[base..base + slice_len].copy_from_slice(src);
            }
            Tensor::new_f32(data.shape.clone(), out)
        }
        _ => Err(Error::shape("scatter_nd: only f32 data/updates supported")),
    }
}
