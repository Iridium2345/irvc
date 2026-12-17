//! Host `Expand`: metadata relabel, block repeat, then index-map fallback.

use irvc_core::{
    Error, Result, Tensor, TensorData, broadcast_shape, broadcast_strides, flat_index,
};

use super::remap;

fn collapsed(shape: &[usize]) -> Vec<usize> {
    shape.iter().copied().filter(|&d| d != 1).collect()
}

fn repeat_typed<T: Copy>(src: &[T], total: usize, reps: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(total);
    for _ in 0..reps {
        out.extend_from_slice(src);
    }
    out
}

fn repeat_tensor(t: &Tensor, total: usize, reps: usize, out_shape: Vec<usize>) -> Tensor {
    let data = match &t.data {
        TensorData::F32(v) => TensorData::F32(repeat_typed(v, total, reps)),
        TensorData::I64(v) => TensorData::I64(repeat_typed(v, total, reps)),
        TensorData::I32(v) => TensorData::I32(repeat_typed(v, total, reps)),
        TensorData::Bool(v) => TensorData::Bool(repeat_typed(v, total, reps)),
        TensorData::U8(v) => TensorData::U8(repeat_typed(v, total, reps)),
    };
    Tensor {
        shape: out_shape,
        data,
    }
}

fn expand_map(t: &Tensor, out_shape: Vec<usize>, total: usize) -> Result<Tensor> {
    let b_strides = broadcast_strides(&t.shape, &out_shape)?;
    let mut map = Vec::with_capacity(total);
    let mut idx = vec![0usize; out_shape.len()];
    for _ in 0..total {
        map.push(flat_index(&idx, &b_strides));
        for d in (0..out_shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    remap(t, out_shape, &map)
}

pub fn expand(t: &Tensor, target: &[i64]) -> Result<Tensor> {
    let target_shape: Vec<usize> = target
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| Error::shape(format!("expand: negative target dim {d}")))
        })
        .collect::<Result<_>>()?;
    let out_shape = broadcast_shape(&t.shape, &target_shape)?;
    let total: usize = out_shape.iter().product();
    if collapsed(&t.shape) == collapsed(&out_shape) {
        return Ok(Tensor {
            shape: out_shape,
            data: t.data.clone(),
        });
    }
    let lead = out_shape.len() - t.shape.len();
    if lead > 0 && out_shape[lead..] == t.shape[..] {
        let reps: usize = out_shape[..lead].iter().product();
        return Ok(repeat_tensor(t, total, reps, out_shape));
    }
    expand_map(t, out_shape, total)
}
