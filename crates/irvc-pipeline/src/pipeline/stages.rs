//! Pipeline stage implementations: ContentVec, RMVPE/F0, generator and helpers.

use std::collections::HashMap;
use std::time::Instant;

use irvc_backend::Backend;
use irvc_core::{Error, Result, Tensor};

use super::{F0_HOP_16K, HUBERT_SR, OfflinePipeline};
use crate::audio;
use crate::f0;
use crate::mel;
use crate::numpy_rng::NumpyRng;
use crate::resample;

/// Inputs of the generator stage.
pub(super) struct GeneratorInputs<'a> {
    pub feats: &'a [f32],
    pub pitch: &'a [i64],
    pub pitchf: &'a [f32],
    pub rnd: &'a [f32],
    pub t_len: usize,
}

impl OfflinePipeline {
    pub(super) fn run_features(
        &self,
        wav_main: &[f32],
        backend: &dyn Backend,
        sr: u32,
        pad_seconds: usize,
    ) -> Result<Vec<f32>> {
        let sr_u32 = sr;
        let wav16 = resample::resample(wav_main, sr_u32, HUBERT_SR)?;
        let wav16 = if self.params.highpass {
            audio::highpass_16k(&wav16)?
        } else {
            wav16
        };
        let pad16 = HUBERT_SR as usize * pad_seconds;
        let wav16p = audio::reflect_pad(&wav16, pad16, pad16);
        let n = wav16p.len();
        let mut feeds = HashMap::new();
        feeds.insert(
            "source".to_string(),
            Tensor::new_f32(vec![1, 1, n], wav16p)?,
        );
        let out = self.contentvec.run(&feeds, backend)?;
        let embed = out
            .get("embed")
            .ok_or_else(|| Error::inference("contentvec output `embed` missing"))?;
        let ev = embed.as_f32()?;
        let dim = self.meta.feature_dim;
        if ev.len() % dim != 0 {
            return Err(Error::shape(format!(
                "contentvec output len {} not divisible by {dim}",
                ev.len()
            )));
        }
        let seq = ev.len() / dim;
        let mut feats = Vec::with_capacity(seq * 2 * dim);
        for t in 0..seq {
            let row = &ev[t * dim..(t + 1) * dim];
            feats.extend_from_slice(row);
            feats.extend_from_slice(row);
        }
        Ok(feats)
    }

    pub(super) fn run_f0(
        &self,
        wav_main: &[f32],
        backend: &dyn Backend,
        sr: u32,
        pad_seconds: usize,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let pad_main = sr as usize * pad_seconds;
        let wav_padded = audio::reflect_pad(wav_main, pad_main, pad_main);
        let wav16 = resample::resample(&wav_padded, sr, HUBERT_SR)?;
        let wav16 = if self.params.highpass {
            audio::highpass_16k(&wav16)?
        } else {
            wav16
        };
        let (mel_buf, n_frames) = mel::log_mel(&wav16, &self.mel_basis)?;
        let raw_f0 = f0::run_rmvpe(&self.rmvpe, backend, &mel_buf, n_frames)?;
        let hop = F0_HOP_16K * sr as usize / HUBERT_SR as usize;
        let pitch_len = wav_padded.len() / hop;
        let mut pitchf = f0::interp_uniform(&raw_f0, pitch_len);
        if self.params.filter_radius >= 3 {
            pitchf = f0::median_filter(&pitchf, self.params.filter_radius);
        }
        if self.params.f0_repair {
            pitchf = crate::f0_repair::repair(&pitchf);
        }
        if self.params.f0_autotune {
            pitchf = f0::autotune_f0(&pitchf, self.params.f0_autotune_strength);
        } else {
            let shift = if self.params.proposed_pitch {
                let up = f0::proposed_pitch_up_key(&pitchf, self.params.proposed_pitch_threshold);
                self.params.pitch + up
            } else {
                self.params.pitch
            };
            let mult = 2.0f64.powf(shift as f64 / 12.0) as f32;
            if mult != 1.0 {
                for v in pitchf.iter_mut() {
                    *v *= mult;
                }
            }
        }
        let pitch = f0::quantize_pitch(&pitchf, 0);
        Ok((pitch, pitchf))
    }

    pub(super) fn protect_rows(
        &self,
        feats: &mut [f32],
        t_len: usize,
        pitchf: &[f32],
    ) -> Result<()> {
        if self.params.protect >= 0.5 {
            return Ok(());
        }
        let dim = self.meta.feature_dim;
        if feats.len() != t_len * dim || pitchf.len() != t_len {
            return Err(Error::shape("protect: length mismatch"));
        }
        for t in 0..t_len {
            let m = if pitchf[t] > 0.0 {
                1.0
            } else {
                self.params.protect
            };
            let row = &mut feats[t * dim..(t + 1) * dim];
            for v in row.iter_mut() {
                *v *= m;
            }
        }
        Ok(())
    }

    pub(super) fn draw_rnd(&self, t_len: usize) -> Result<Vec<f32>> {
        let seed = u32::try_from(self.params.rnd_seed)
            .map_err(|_| Error::params("rnd_seed exceeds NumPy u32 range"))?;
        let mut rng = NumpyRng::new(seed);
        Ok(rng.randn_f32(192 * t_len))
    }

    pub(super) fn run_generator(
        &self,
        backend: &dyn Backend,
        inp: &GeneratorInputs<'_>,
    ) -> Result<Vec<f32>> {
        let dim = self.meta.feature_dim;
        let t_len = inp.t_len;
        if inp.feats.len() != t_len * dim || inp.pitch.len() != t_len || inp.pitchf.len() != t_len {
            return Err(Error::shape("generator: input length mismatch"));
        }
        let mut feeds = HashMap::new();
        feeds.insert(
            "phone".to_string(),
            Tensor::new_f32(vec![1, t_len, dim], inp.feats.to_vec())?,
        );
        feeds.insert(
            "phone_lengths".to_string(),
            Tensor::new_i64(vec![1], vec![t_len as i64])?,
        );
        feeds.insert(
            "pitch".to_string(),
            Tensor::new_i64(vec![1, t_len], inp.pitch.to_vec())?,
        );
        feeds.insert(
            "pitchf".to_string(),
            Tensor::new_f32(vec![1, t_len], inp.pitchf.to_vec())?,
        );
        feeds.insert(
            "ds".to_string(),
            Tensor::new_i64(vec![1], vec![self.params.sid])?,
        );
        feeds.insert(
            "rnd".to_string(),
            Tensor::new_f32(vec![1, 192, t_len], inp.rnd.to_vec())?,
        );
        let out = self.generator.run(&feeds, backend)?;
        let audio = out
            .get("audio")
            .ok_or_else(|| Error::inference("generator output `audio` missing"))?;
        Ok(audio.as_f32()?.to_vec())
    }
}

pub(super) fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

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
    if pitchf.len() < t_len {
        *pitchf = f0::interp_uniform(pitchf, t_len);
    } else {
        pitchf.truncate(t_len);
    }
    if pitch.len() != t_len || pitchf.len() != t_len {
        return Err(Error::shape("align_lengths: unexpected sizes"));
    }
    let _ = dim;
    Ok(())
}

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
