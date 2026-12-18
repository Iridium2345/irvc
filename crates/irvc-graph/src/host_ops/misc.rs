//! Miscellaneous host tensor ops: batch normalization and constant fill.

use irvc_core::{Error, Result, Tensor, TensorData};

/// Per-channel parameters for inference-mode BatchNormalization.
pub struct BatchNormParams<'a> {
    pub scale: &'a Tensor,
    pub bias: &'a Tensor,
    pub mean: &'a Tensor,
    pub var: &'a Tensor,
    pub eps: f32,
}

/// Inference-mode BatchNormalization over the channel axis (rank >= 2).
pub fn batch_norm(x: &Tensor, params: &BatchNormParams<'_>) -> Result<Tensor> {
    let xv = x.as_f32()?;
    let sv = params.scale.as_f32()?;
    let bv = params.bias.as_f32()?;
    let mv = params.mean.as_f32()?;
    let vv = params.var.as_f32()?;
    let eps = params.eps;
    let c = sv.len();
    if bv.len() != c || mv.len() != c || vv.len() != c {
        return Err(Error::shape("batch_norm parameter length mismatch"));
    }
    if x.rank() < 2 || x.shape[1] != c {
        return Err(Error::shape(format!(
            "batch_norm channel dim {:?} != {c}",
            x.shape
        )));
    }
    let (f, b) = bn_affine(sv, bv, mv, vv, eps);
    let outer = x.shape[0];
    let inner = xv.len() / (outer * c);
    let mut out = vec![0.0f32; xv.len()];
    for n in 0..outer {
        for ch in 0..c {
            let base = (n * c + ch) * inner;
            for j in 0..inner {
                out[base + j] = xv[base + j] * f[ch] + b[ch];
            }
        }
    }
    Tensor::new_f32(x.shape.clone(), out)
}

/// Per-channel affine factors of inference-mode BatchNormalization:
/// `y = x * f + b` with `f = scale / sqrt(var + eps)` and `b = bias - mean * f`.
/// Shared by the host kernel and the device rewrite so both use one formula.
pub fn bn_affine(
    scale: &[f32],
    bias: &[f32],
    mean: &[f32],
    var: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let c = scale.len();
    let mut f = Vec::with_capacity(c);
    let mut b = Vec::with_capacity(c);
    for ch in 0..c {
        let fc = scale[ch] / (var[ch] + eps).sqrt();
        f.push(fc);
        b.push(bias[ch] - mean[ch] * fc);
    }
    (f, b)
}

pub fn constant_of_shape(shape_t: &Tensor, value: Option<&Tensor>) -> Result<Tensor> {
    let shape = shape_t.to_shape_vec()?;
    let n: usize = shape.iter().product();
    let data = match value.map(|v| &v.data) {
        None => TensorData::F32(vec![0.0; n]),
        Some(TensorData::F32(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::F32(vec![s; n])
        }
        Some(TensorData::I64(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::I64(vec![s; n])
        }
        Some(TensorData::I32(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::I32(vec![s; n])
        }
        Some(TensorData::Bool(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::Bool(vec![s; n])
        }
        Some(TensorData::U8(v)) => {
            let s = *v
                .first()
                .ok_or_else(|| Error::shape("constant_of_shape: empty value"))?;
            TensorData::U8(vec![s; n])
        }
    };
    Ok(Tensor { shape, data })
}
