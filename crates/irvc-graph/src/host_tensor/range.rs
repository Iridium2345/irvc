//! Host `Range` op for float and integer tensors.

use irvc_core::{Error, Result, Tensor, TensorData};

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
