//! Pitch protection: unvoiced feature rows blend the indexed row with the
//! pre-index ContentVec row (`feats = protect·feats + (1−protect)·raw`).

use irvc_core::{Error, Result};

/// Blend `feats` rows with `raw` for unvoiced frames (`pitchf <= 0`).
///
/// `raw` is the ContentVec output before index blending (same shape as
/// `feats`: `t_len * dim` samples). Voiced rows are left untouched and
/// `protect >= 0.5` is a no-op. Returns `Error::Shape` on length mismatch.
pub fn blend_rows(feats: &mut [f32], raw: &[f32], pitchf: &[f32], protect: f32) -> Result<()> {
    if protect >= 0.5 {
        return Ok(());
    }
    let t_len = pitchf.len();
    if t_len == 0 || !feats.len().is_multiple_of(t_len) {
        return Err(Error::shape("protect: length mismatch"));
    }
    let dim = feats.len() / t_len;
    if raw.len() != feats.len() {
        return Err(Error::shape("protect: raw feature length mismatch"));
    }
    let keep = 1.0 - protect;
    for t in 0..t_len {
        if pitchf[t] > 0.0 {
            continue;
        }
        let row = &mut feats[t * dim..(t + 1) * dim];
        let raw_row = &raw[t * dim..(t + 1) * dim];
        for (v, r) in row.iter_mut().zip(raw_row) {
            *v = protect * *v + keep * *r;
        }
    }
    Ok(())
}
