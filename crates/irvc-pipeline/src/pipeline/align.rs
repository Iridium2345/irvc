//! Row alignment and output trimming helpers shared by the pipeline drivers.

use irvc_core::{Error, Result};

use crate::f0;

/// Fit a raw F0 curve to `t_len` rows (interpolate when short, truncate when
/// long).
pub(super) fn align_pitchf(t_len: usize, pitchf: &mut Vec<f32>) -> Result<()> {
    if pitchf.len() < t_len {
        *pitchf = f0::interp_uniform(pitchf, t_len);
    } else {
        pitchf.truncate(t_len);
    }
    if pitchf.len() != t_len {
        return Err(Error::shape("align_pitchf: unexpected size"));
    }
    Ok(())
}

/// Fit `pitch` and `pitchf` to `t_len` rows. The quantized `pitch` is padded
/// with its last value (or truncated) and `pitchf` by [`align_pitchf`].
pub(super) fn align_lengths(
    t_len: usize,
    dim: usize,
    pitch: &mut Vec<i64>,
    pitchf: &mut Vec<f32>,
) -> Result<()> {
    if pitch.len() < t_len {
        let last = pitch.last().copied().unwrap_or(1);
        pitch.resize(t_len, last);
    } else {
        pitch.truncate(t_len);
    }
    align_pitchf(t_len, pitchf)?;
    if pitch.len() != t_len || pitchf.len() != t_len {
        return Err(Error::shape("align_lengths: unexpected sizes"));
    }
    let _ = dim;
    Ok(())
}

/// Cut the leading `pad_main` samples from a padded generator output and fit
/// the result to `original_length`.
pub(super) fn trim_output(
    audio_padded: &[f32],
    pad_main: usize,
    original_length: usize,
) -> Result<Vec<f32>> {
    if audio_padded.len() < pad_main {
        return Err(Error::shape(format!(
            "generator output {} shorter than pad {pad_main}",
            audio_padded.len()
        )));
    }
    let end = (pad_main + original_length).min(audio_padded.len());
    let mut out = audio_padded[pad_main..end].to_vec();
    if out.len() < original_length {
        out.resize(original_length, 0.0);
    }
    Ok(out)
}
