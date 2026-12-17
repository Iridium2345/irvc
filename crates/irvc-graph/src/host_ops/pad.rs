//! Host `Pad` (constant mode): fill the output, then copy overlap rows.

use irvc_core::{Error, Result, Tensor, TensorData, strides};

/// Source/destination copy box for one constant-mode pad.
struct PadBox {
    src_lo: Vec<usize>,
    dst_lo: Vec<usize>,
    dims: Vec<usize>,
}

fn pad_box(shape: &[usize], out_shape: &[usize], pads: &[i64]) -> PadBox {
    let rank = shape.len();
    let mut b = PadBox {
        src_lo: vec![0; rank],
        dst_lo: vec![0; rank],
        dims: vec![0; rank],
    };
    for d in 0..rank {
        let lo = (-pads[d]).max(0);
        let hi = (shape[d] as i64).min(out_shape[d] as i64 - pads[d]);
        if hi > lo {
            b.src_lo[d] = lo as usize;
            b.dst_lo[d] = (lo + pads[d]) as usize;
            b.dims[d] = (hi - lo) as usize;
        }
    }
    b
}

/// Fill `out_shape` with `fill` and copy the overlap box row by row; the
/// innermost axis is contiguous in source and destination.
fn pad_typed<T: Copy>(
    src: &[T],
    shape: &[usize],
    out_shape: &[usize],
    pads: &[i64],
    fill: T,
) -> Vec<T> {
    let rank = shape.len();
    if pads.iter().all(|&p| p == 0) || rank == 0 {
        return src.to_vec();
    }
    let total: usize = out_shape.iter().product();
    let mut out = vec![fill; total];
    let b = pad_box(shape, out_shape, pads);
    if b.dims.contains(&0) {
        return out;
    }
    let outer_dims = &b.dims[..rank - 1];
    let outer_count: usize = outer_dims.iter().product();
    let inner = b.dims[rank - 1];
    let sst = strides(shape);
    let ost = strides(out_shape);
    let mut idx = vec![0usize; rank - 1];
    let mut sb = 0usize;
    let mut db = 0usize;
    for d in 0..rank - 1 {
        sb += b.src_lo[d] * sst[d];
        db += b.dst_lo[d] * ost[d];
    }
    for _ in 0..outer_count {
        let s0 = sb + b.src_lo[rank - 1];
        let d0 = db + b.dst_lo[rank - 1];
        out[d0..d0 + inner].copy_from_slice(&src[s0..s0 + inner]);
        for d in (0..rank - 1).rev() {
            idx[d] += 1;
            sb += sst[d];
            db += ost[d];
            if idx[d] < outer_dims[d] {
                break;
            }
            idx[d] = 0;
            sb -= sst[d] * outer_dims[d];
            db -= ost[d] * outer_dims[d];
        }
    }
    out
}

pub fn pad(t: &Tensor, pads: &[i64], mode: &str, value: f32) -> Result<Tensor> {
    if mode != "constant" {
        return Err(Error::unsupported(&format!("Pad mode {mode}")));
    }
    let rank = t.rank();
    if pads.len() != 2 * rank {
        return Err(Error::shape(format!(
            "pad: pads len {} != 2*rank {rank}",
            pads.len()
        )));
    }
    let mut out_shape: Vec<usize> = Vec::with_capacity(rank);
    for d in 0..rank {
        let dim = t.shape[d] as i64 + pads[d] + pads[rank + d];
        if dim <= 0 {
            return Err(Error::shape(format!(
                "pad: axis {d} output dim {dim} <= 0 (shape {:?}, pads {pads:?})",
                t.shape
            )));
        }
        out_shape.push(dim as usize);
    }
    macro_rules! do_pad {
        ($variant:ident, $fill:expr) => {{
            let TensorData::$variant(src) = &t.data else {
                return Err(Error::shape("pad: dtype mismatch"));
            };
            TensorData::$variant(pad_typed(src, &t.shape, &out_shape, pads, $fill))
        }};
    }
    let data = match &t.data {
        TensorData::F32(_) => do_pad!(F32, value),
        TensorData::I64(_) => do_pad!(I64, value as i64),
        TensorData::I32(_) => do_pad!(I32, value as i32),
        TensorData::Bool(_) => do_pad!(Bool, value != 0.0),
        TensorData::U8(_) => do_pad!(U8, value as u8),
    };
    Ok(Tensor {
        shape: out_shape,
        data,
    })
}
