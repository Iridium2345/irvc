//! Offline conversion orchestration: resampling, front stages, index, generator, post.

use std::time::Instant;

use irvc_core::{Error, Result};

use super::stages::{GeneratorInputs, align_lengths, ms_since, trim_output};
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
        let pad_main = sr as usize * PAD_SECONDS;
        let front = self.run_front(&wav_main, backends, sr)?;
        let t_len = front.feats_raw.len() / self.meta.feature_dim;
        let mut feats = front.feats_raw;
        let mut pitch = front.pitch;
        let mut pitchf = front.pitchf;
        align_lengths(t_len, self.meta.feature_dim, &mut pitch, &mut pitchf)?;
        let index_ms = self.apply_index(&mut feats, t_len)?;
        self.protect_rows(&mut feats, t_len, &pitchf)?;
        let t = Instant::now();
        let rnd = self.draw_rnd(t_len)?;
        let inputs = GeneratorInputs {
            feats: &feats,
            pitch: &pitch,
            pitchf: &pitchf,
            rnd: &rnd,
            t_len,
        };
        let audio_padded = self.run_generator(backends.generator, &inputs)?;
        let generator_ms = ms_since(t);
        let t = Instant::now();
        let mut out = trim_output(&audio_padded, pad_main, original_length)?;
        post::change_rms(&wav_main, &mut out, sr, self.params.rms_mix_rate);
        post::peak_normalize(&mut out);
        let post_ms = ms_since(t);
        let total_ms = ms_since(t_all);
        let stage_ms = vec![
            ("contentvec".to_string(), front.features_ms),
            ("rmvpe".to_string(), front.f0_ms),
            ("index".to_string(), index_ms),
            ("generator".to_string(), generator_ms),
            ("post".to_string(), post_ms),
        ];
        Ok(build_result(sr, out, total_ms, original_length, stage_ms))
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
