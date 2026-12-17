//! Offline voice-conversion pipeline: ContentVec + RMVPE + index + generator + post.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use irvc_backend::Backend;
use irvc_core::{Error, Result, Tensor};
use irvc_graph::Graph;

use crate::audio;
use crate::config::{ModelMeta, Params};
use crate::f0;
use crate::index::IvfFlatIndex;
use crate::mel;
use crate::numpy_rng::NumpyRng;
use crate::post;
use crate::resample;

const PAD_SECONDS: usize = 3;
const HUBERT_SR: u32 = 16000;
const F0_HOP_16K: usize = 160;

/// Per-stage backend bindings; stages may run on different compute backends.
pub struct StageBackends<'a> {
    pub features: &'a dyn Backend,
    pub f0: &'a dyn Backend,
    pub generator: &'a dyn Backend,
}

/// Timing summary of one offline conversion.
#[derive(Debug, Clone, Default)]
pub struct ConvertMetrics {
    pub total_ms: f64,
    pub rtf: f32,
    pub stage_ms: Vec<(String, f64)>,
}

/// Offline conversion output.
pub struct ConvertResult {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
    pub metrics: ConvertMetrics,
}

/// Loaded offline pipeline (three graphs + mel basis + optional index).
pub struct OfflinePipeline {
    pub meta: ModelMeta,
    pub params: Params,
    pub contentvec: Graph,
    pub rmvpe: Graph,
    pub generator: Graph,
    pub mel_basis: Vec<f32>,
    pub index: Option<IvfFlatIndex>,
}

impl OfflinePipeline {
    /// Load model metadata, graphs, mel basis and index from directories.
    pub fn load(
        model_dir: &Path,
        share_dir: &Path,
        fixtures_dir: &Path,
        params: Params,
    ) -> Result<Self> {
        params.validate_config()?;
        let meta = ModelMeta::from_file(&model_dir.join("model.toml"))?;
        if params.sample_rate != meta.sample_rate {
            return Err(Error::params(format!(
                "params sample_rate {} != model.toml sample_rate {}",
                params.sample_rate, meta.sample_rate
            )));
        }
        if meta.f0_method != "rmvpe" || params.f0_method != "rmvpe" {
            return Err(Error::model(format!(
                "unsupported f0 method model=`{}` params=`{}`",
                meta.f0_method, params.f0_method
            )));
        }
        let embedder_path = match meta.embedder_method.as_str() {
            "contentvec" => share_dir.join("vec-768-layer-12.onnx"),
            other => {
                return Err(Error::model(format!(
                    "unsupported embedder_method `{other}`"
                )));
            }
        };
        let rmvpe_path = share_dir.join("rmvpe.onnx");
        let generator_path = model_dir.join(&meta.model_path);
        let contentvec = load_graph(&embedder_path, "contentvec", params.rnd_seed)?;
        let rmvpe = load_graph(&rmvpe_path, "rmvpe", params.rnd_seed)?;
        let generator = load_graph(&generator_path, "generator", params.rnd_seed)?;
        let mel_basis = mel::load_basis(&fixtures_dir.join("mel_basis_htk.npy"))?;
        let index = match &meta.index_path {
            Some(rel) if params.index_rate > 0.0 => {
                let idx = IvfFlatIndex::load(&model_dir.join(rel))?;
                if idx.d != meta.feature_dim {
                    return Err(Error::shape(format!(
                        "index dim {} != feature_dim {}",
                        idx.d, meta.feature_dim
                    )));
                }
                Some(idx)
            }
            _ => None,
        };
        Ok(Self {
            meta,
            params,
            contentvec,
            rmvpe,
            generator,
            mel_basis,
            index,
        })
    }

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
        let wav_main = if input_sr == sr {
            input.to_vec()
        } else {
            resample::resample(input, input_sr, sr)?
        };
        let original_length = wav_main.len();
        let pad_main = sr as usize * PAD_SECONDS;

        let (feats_res, f0_res) = std::thread::scope(|s| {
            let f = s.spawn(|| {
                let t = Instant::now();
                let r = self.run_features(&wav_main, backends.features, sr);
                (r, ms_since(t))
            });
            let t = Instant::now();
            let f0 = self.run_f0(&wav_main, backends.f0, sr);
            let f0_ms = ms_since(t);
            let (feats, features_ms) = f.join().expect("features stage thread panicked");
            ((feats, features_ms), (f0, f0_ms))
        });
        let (feats_raw, features_ms) = feats_res;
        let feats_raw = feats_raw?;
        let (f0_out, f0_ms) = f0_res;
        let (mut pitch, mut pitchf) = f0_out?;

        let t_len = feats_raw.len() / self.meta.feature_dim;
        let mut feats = feats_raw;
        let dim = self.meta.feature_dim;
        align_lengths(t_len, dim, &mut pitch, &mut pitchf)?;

        let t = Instant::now();
        if let Some(idx) = &self.index {
            idx.blend(&mut feats, t_len, self.params.index_rate)?;
        }
        let index_ms = ms_since(t);

        self.protect_rows(&mut feats, t_len, &pitchf)?;

        let t = Instant::now();
        let rnd = self.draw_rnd(t_len)?;
        let audio_padded =
            self.run_generator(backends.generator, &feats, &pitch, &pitchf, &rnd, t_len)?;
        let generator_ms = ms_since(t);

        let t = Instant::now();
        let mut out = trim_output(&audio_padded, pad_main, original_length)?;
        post::change_rms(&wav_main, &mut out, sr, self.params.rms_mix_rate);
        post::peak_normalize(&mut out);
        let post_ms = ms_since(t);

        let total_ms = ms_since(t_all);
        let audio_seconds = original_length as f64 / sr as f64;
        let rtf = if audio_seconds > 0.0 {
            (total_ms / 1000.0 / audio_seconds) as f32
        } else {
            0.0
        };
        let metrics = ConvertMetrics {
            total_ms,
            rtf,
            stage_ms: vec![
                ("contentvec".to_string(), features_ms),
                ("rmvpe".to_string(), f0_ms),
                ("index".to_string(), index_ms),
                ("generator".to_string(), generator_ms),
                ("post".to_string(), post_ms),
            ],
        };
        Ok(ConvertResult {
            sample_rate: sr,
            samples: out,
            metrics,
        })
    }

    fn run_features(&self, wav_main: &[f32], backend: &dyn Backend, sr: u32) -> Result<Vec<f32>> {
        let sr_u32 = sr;
        let wav16 = resample::resample(wav_main, sr_u32, HUBERT_SR)?;
        let pad16 = HUBERT_SR as usize * PAD_SECONDS;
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

    fn run_f0(
        &self,
        wav_main: &[f32],
        backend: &dyn Backend,
        sr: u32,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let pad_main = sr as usize * PAD_SECONDS;
        let wav_padded = audio::reflect_pad(wav_main, pad_main, pad_main);
        let wav16 = resample::resample(&wav_padded, sr, HUBERT_SR)?;
        let (mel_buf, n_frames) = mel::log_mel(&wav16, &self.mel_basis)?;
        let raw_f0 = f0::run_rmvpe(&self.rmvpe, backend, &mel_buf, n_frames)?;
        let hop = F0_HOP_16K * sr as usize / HUBERT_SR as usize;
        let pitch_len = wav_padded.len() / hop;
        let mut pitchf = f0::interp_uniform(&raw_f0, pitch_len);
        if self.params.filter_radius >= 3 {
            pitchf = f0::median_filter(&pitchf, self.params.filter_radius);
        }
        let mult = 2.0f64.powf(self.params.pitch as f64 / 12.0) as f32;
        if mult != 1.0 {
            for v in pitchf.iter_mut() {
                *v *= mult;
            }
        }
        let pitch = f0::quantize_pitch(&pitchf, 0);
        Ok((pitch, pitchf))
    }

    fn protect_rows(&self, feats: &mut [f32], t_len: usize, pitchf: &[f32]) -> Result<()> {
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

    fn draw_rnd(&self, t_len: usize) -> Result<Vec<f32>> {
        let seed = u32::try_from(self.params.rnd_seed)
            .map_err(|_| Error::params("rnd_seed exceeds NumPy u32 range"))?;
        let mut rng = NumpyRng::new(seed);
        Ok(rng.randn_f32(192 * t_len))
    }

    fn run_generator(
        &self,
        backend: &dyn Backend,
        feats: &[f32],
        pitch: &[i64],
        pitchf: &[f32],
        rnd: &[f32],
        t_len: usize,
    ) -> Result<Vec<f32>> {
        let dim = self.meta.feature_dim;
        if feats.len() != t_len * dim || pitch.len() != t_len || pitchf.len() != t_len {
            return Err(Error::shape("generator: input length mismatch"));
        }
        let mut feeds = HashMap::new();
        feeds.insert(
            "phone".to_string(),
            Tensor::new_f32(vec![1, t_len, dim], feats.to_vec())?,
        );
        feeds.insert(
            "phone_lengths".to_string(),
            Tensor::new_i64(vec![1], vec![t_len as i64])?,
        );
        feeds.insert(
            "pitch".to_string(),
            Tensor::new_i64(vec![1, t_len], pitch.to_vec())?,
        );
        feeds.insert(
            "pitchf".to_string(),
            Tensor::new_f32(vec![1, t_len], pitchf.to_vec())?,
        );
        feeds.insert("ds".to_string(), Tensor::new_i64(vec![1], vec![0])?);
        feeds.insert(
            "rnd".to_string(),
            Tensor::new_f32(vec![1, 192, t_len], rnd.to_vec())?,
        );
        let out = self.generator.run(&feeds, backend)?;
        let audio = out
            .get("audio")
            .ok_or_else(|| Error::inference("generator output `audio` missing"))?;
        Ok(audio.as_f32()?.to_vec())
    }
}

fn load_graph(path: &Path, label: &str, seed: u64) -> Result<Graph> {
    if !path.is_file() {
        return Err(Error::model(format!(
            "{label} model missing: {}",
            path.display()
        )));
    }
    Graph::from_file(path, seed)
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn align_lengths(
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

fn trim_output(audio_padded: &[f32], pad_main: usize, original_length: usize) -> Result<Vec<f32>> {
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
