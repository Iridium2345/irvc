//! Offline conversion orchestration: resampling, front stages, index, generator, post.

use std::time::Instant;

use irvc_core::{Error, Result};

use super::align::{align_lengths, trim_output};
use super::refine::{StageMs, refine_pipeline};
use super::stages::{GeneratorInputs, ms_since};
use super::{ConvertMetrics, ConvertResult, OfflinePipeline, PAD_SECONDS, StageBackends};
use crate::post;
use crate::resample;

struct FrontOutput {
    feats_raw: Vec<f32>,
    features_ms: f64,
    pitch: Vec<i64>,
    pitchf: Vec<f32>,
    f0_ms: f64,
}

/// Result and wall time of each front stage: ContentVec features, then RMVPE
/// `(pitch, pitchf)`.
type FrontStages = ((Result<Vec<f32>>, f64), (Result<(Vec<i64>, Vec<f32>)>, f64));

impl OfflinePipeline {
    /// Convert mono float samples at `input_sr` through the full offline chain.
    pub fn convert(
        &self,
        backends: &StageBackends<'_>,
        input_sr: u32,
        input: &[f32],
    ) -> Result<ConvertResult> {
        if input.is_empty() {
            return Err(Error::params("empty input audio"));
        }
        let t_all = Instant::now();
        let sr = self.meta.sample_rate;
        let wav_main = resample_input(input, input_sr, sr)?;
        let original_length = wav_main.len();
        let mut ms = StageMs::default();
        let mut audio = self.convert_core(backends, &wav_main, &mut ms)?;
        if self.params.refine_passes > 0 {
            let refine = refine_pipeline(self);
            for _ in 0..self.params.refine_passes {
                audio = refine.convert_core(backends, &audio, &mut ms)?;
            }
        }
        let t = Instant::now();
        let (out, out_sr) = self.finish_audio(&wav_main, sr, audio)?;
        let post_ms = ms_since(t);
        let total_ms = ms_since(t_all);
        let stage_ms = ms.into_vec(post_ms);
        Ok(build_result(
            out_sr,
            out,
            total_ms,
            original_length,
            stage_ms,
        ))
    }

    /// Front, index, formant smoothing, protect and generator for one pass on
    /// audio at the model sample rate; returns the trimmed output.
    fn convert_core(
        &self,
        backends: &StageBackends<'_>,
        wav_main: &[f32],
        ms: &mut StageMs,
    ) -> Result<Vec<f32>> {
        let sr = self.meta.sample_rate;
        let pad_main = sr as usize * PAD_SECONDS;
        let original_length = wav_main.len();
        let front = self.run_front(wav_main, backends, sr)?;
        ms.add_front(front.features_ms, front.f0_ms);
        let dim = self.meta.feature_dim;
        let t_len = front.feats_raw.len() / dim;
        let raw_feats = front.feats_raw.clone();
        let mut feats = front.feats_raw;
        let mut pitch = front.pitch;
        let mut pitchf = front.pitchf;
        align_lengths(t_len, dim, &mut pitch, &mut pitchf)?;
        ms.add_index(self.apply_index(&mut feats, t_len)?);
        crate::formant::smooth_rows(&mut feats, t_len, dim, self.params.formant_smooth);
        self.protect_rows(&mut feats, &raw_feats, t_len, &pitchf)?;
        let (audio_padded, generator_ms) =
            self.generator_stage(backends.generator, &feats, &pitch, &pitchf, t_len)?;
        ms.add_generator(generator_ms);
        trim_output(&audio_padded, pad_main, original_length)
    }

    /// Draw the noise and run the generator stage; returns its output and ms.
    fn generator_stage(
        &self,
        backend: &dyn irvc_backend::Backend,
        feats: &[f32],
        pitch: &[i64],
        pitchf: &[f32],
        t_len: usize,
    ) -> Result<(Vec<f32>, f64)> {
        let t = Instant::now();
        let rnd = self.draw_rnd(t_len)?;
        let inputs = GeneratorInputs {
            feats,
            pitch,
            pitchf,
            rnd: &rnd,
            t_len,
        };
        let audio = self.run_generator(backend, &inputs)?;
        Ok((audio, ms_since(t)))
    }

    /// Post chain on the trimmed conversion output: RMS mix, optional denoise,
    /// optional effects, optional output resample, peak normalisation.
    fn finish_audio(
        &self,
        wav_main: &[f32],
        sr: u32,
        mut out: Vec<f32>,
    ) -> Result<(Vec<f32>, u32)> {
        post::change_rms(wav_main, &mut out, sr, self.params.rms_mix_rate);
        if self.params.clean_audio {
            out = crate::denoise::spectral_gate(&out, sr, self.params.clean_strength);
        }
        if self.params.post_process {
            crate::post_fx::apply(&mut out, sr, &self.params.post);
        }
        let mut out_sr = sr;
        if self.params.resample_sr > 0 && self.params.resample_sr != sr {
            out = resample::resample(&out, sr, self.params.resample_sr)?;
            out_sr = self.params.resample_sr;
        }
        post::peak_normalize(&mut out);
        Ok((out, out_sr))
    }

    fn run_front(
        &self,
        wav_main: &[f32],
        backends: &StageBackends<'_>,
        sr: u32,
    ) -> Result<FrontOutput> {
        let ((feats, features_ms), (f0, f0_ms)) = if backends.front_parallel() {
            self.front_concurrent(wav_main, backends, sr)
        } else {
            self.front_sequential(wav_main, backends, sr)
        };
        let feats_raw = feats?;
        let (pitch, pitchf) = f0?;
        Ok(FrontOutput {
            feats_raw,
            features_ms,
            pitch,
            pitchf,
            f0_ms,
        })
    }

    fn front_concurrent(
        &self,
        wav_main: &[f32],
        backends: &StageBackends<'_>,
        sr: u32,
    ) -> FrontStages {
        std::thread::scope(|s| {
            let f = s.spawn(|| {
                let t = Instant::now();
                let r = self.run_features(wav_main, backends.features, sr, PAD_SECONDS);
                (r, ms_since(t))
            });
            let t = Instant::now();
            let f0 = self.run_f0(wav_main, backends.f0, sr, PAD_SECONDS);
            let f0_ms = ms_since(t);
            let (feats, features_ms) = f.join().expect("features stage thread panicked");
            ((feats, features_ms), (f0, f0_ms))
        })
    }

    fn front_sequential(
        &self,
        wav_main: &[f32],
        backends: &StageBackends<'_>,
        sr: u32,
    ) -> FrontStages {
        let t = Instant::now();
        let feats = self.run_features(wav_main, backends.features, sr, PAD_SECONDS);
        let features_ms = ms_since(t);
        let t = Instant::now();
        let f0 = self.run_f0(wav_main, backends.f0, sr, PAD_SECONDS);
        let f0_ms = ms_since(t);
        ((feats, features_ms), (f0, f0_ms))
    }

    pub(super) fn apply_index(&self, feats: &mut [f32], t_len: usize) -> Result<f64> {
        let t = Instant::now();
        if let Some(idx) = &self.index {
            idx.blend(feats, t_len, self.params.index_rate)?;
        }
        Ok(ms_since(t))
    }
}

fn resample_input(input: &[f32], input_sr: u32, sr: u32) -> Result<Vec<f32>> {
    if input_sr == sr {
        Ok(input.to_vec())
    } else {
        resample::resample(input, input_sr, sr)
    }
}

fn build_result(
    sr: u32,
    out: Vec<f32>,
    total_ms: f64,
    original_length: usize,
    stage_ms: Vec<(String, f64)>,
) -> ConvertResult {
    let audio_seconds = original_length as f64 / sr as f64;
    let rtf = if audio_seconds > 0.0 {
        (total_ms / 1000.0 / audio_seconds) as f32
    } else {
        0.0
    };
    ConvertResult {
        sample_rate: sr,
        samples: out,
        metrics: ConvertMetrics {
            total_ms,
            rtf,
            stage_ms,
        },
    }
}
