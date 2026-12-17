//! CPU kernel for nearest-neighbour Resize (asymmetric coordinate transform).

use irvc_backend::ResizeAttr;
use irvc_core::{Error, MultiIndex, Result, Tensor, flat_index, strides};

pub fn resize(x: &Tensor, scales: &[f32], attr: &ResizeAttr) -> Result<Tensor> {
    if attr.mode != "nearest" {
        return Err(Error::unsupported(&format!("Resize mode {}", attr.mode)));
    }
    if attr.coordinate_transformation_mode != "asymmetric" {
        return Err(Error::unsupported(&format!(
            "Resize coordinate_transformation_mode {}",
            attr.coordinate_transformation_mode
        )));
    }
    if attr.nearest_mode != "floor" {
        return Err(Error::unsupported(&format!(
            "Resize nearest_mode {}",
            attr.nearest_mode
        )));
    }
    let rank = x.rank();
    if scales.len() != rank {
        return Err(Error::shape(format!(
            "resize scales len {} != rank {rank}",
            scales.len()
        )));
    }
    let out_shape: Vec<usize> = x
        .shape
        .iter()
        .zip(scales)
        .map(|(&d, &s)| (d as f32 * s).floor() as usize)
        .collect();
    let numel: usize = out_shape.iter().product();
    let xv = x.as_f32()?;
    let in_strides = strides(&x.shape);
    let mut out = vec![0.0f32; numel];
    for (oi, idx) in MultiIndex::new(&out_shape).enumerate() {
        let mut in_idx = vec![0usize; rank];
        for d in 0..rank {
            let coord = idx[d] as f32 / scales[d];
            let src = coord.floor() as usize;
            in_idx[d] = src.min(x.shape[d] - 1);
        }
        out[oi] = xv[flat_index(&in_idx, &in_strides)];
    }
    Tensor::new_f32(out_shape, out)
}
