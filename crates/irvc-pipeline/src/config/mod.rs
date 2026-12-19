//! Offline inference parameters (TOML config) and model metadata (`model.toml`).

mod keys;
mod toml;
mod validate;
mod validate_fx;

pub use toml::ModelMeta;

use std::path::Path;

use irvc_core::{Error, Result};

use crate::export::ExportFormat;
use crate::post_fx::PostFx;

use keys::{FxOn, default_fx, set_core, set_post};
use validate::validate_extra;
use validate_fx::validate_fx;

/// Offline conversion parameters (`irvc-v2.toml` schema).
#[derive(Debug, Clone)]
pub struct Params {
    pub pitch: i32,
    pub index_rate: f32,
    pub f0_method: String,
    pub sample_rate: u32,
    pub protect: f32,
    pub rms_mix_rate: f32,
    pub filter_radius: usize,
    pub f0_repair: bool,
    pub formant_smooth: f32,
    pub refine_passes: u32,
    pub rnd_seed: u64,
    pub highpass: bool,
    pub f0_autotune: bool,
    pub f0_autotune_strength: f32,
    pub proposed_pitch: bool,
    pub proposed_pitch_threshold: f32,
    pub clean_audio: bool,
    pub clean_strength: f32,
    pub post_process: bool,
    pub post: PostFx,
    pub resample_sr: u32,
    pub export_format: ExportFormat,
    pub sid: i64,
    pub model_dir: String,
    pub model_path: String,
    pub index_path: String,
    pub rt_window_ms: u32,
    pub rt_hop_ms: u32,
    pub rt_right_ctx_ms: u32,
    pub rt_front_ctx_ms: u32,
    pub rt_front_pad_ms: u32,
    pub rt_block_ms: u32,
    pub rt_min_hop_ms: u32,
    pub rt_max_hop_ms: u32,
    pub rt_vad: bool,
    pub rt_vad_threshold_low: f32,
    pub rt_vad_threshold_high: f32,
    pub rt_backlog_limit_ms: f32,
    pub rt_listen: String,
    pub client_server: String,
    pub client_capture: String,
    pub client_playback: String,
    pub client_dev_rate: u32,
    pub client_dev_block_ms: u32,
    pub client_input_wav: String,
    pub client_output_wav: String,
    pub client_duration_ms: u64,
    pub client_stream_id: u32,
    pub client_input_gain: f32,
}

macro_rules! default_params_fields {
    () => {
        Self {
            pitch: 9,
            index_rate: 0.5,
            f0_method: "rmvpe".to_string(),
            sample_rate: 40000,
            protect: 0.2,
            rms_mix_rate: 0.25,
            filter_radius: 5,
            f0_repair: true,
            formant_smooth: 0.6,
            refine_passes: 0,
            rnd_seed: 42,
            highpass: true,
            f0_autotune: false,
            f0_autotune_strength: 1.0,
            proposed_pitch: false,
            proposed_pitch_threshold: 155.0,
            clean_audio: false,
            clean_strength: 0.5,
            post_process: false,
            post: PostFx::default(),
            resample_sr: 0,
            export_format: ExportFormat::Wav,
            sid: 0,
            model_dir: String::new(),
            model_path: String::new(),
            index_path: String::new(),
            rt_window_ms: 1200,
            rt_hop_ms: 400,
            rt_right_ctx_ms: 50,
            rt_front_ctx_ms: 0,
            rt_front_pad_ms: 200,
            rt_block_ms: 50,
            rt_min_hop_ms: 0,
            rt_max_hop_ms: 0,
            rt_vad: true,
            rt_vad_threshold_low: 2.0,
            rt_vad_threshold_high: 4.0,
            rt_backlog_limit_ms: 3000.0,
            rt_listen: "127.0.0.1:17600".to_string(),
            client_server: "127.0.0.1:17600".to_string(),
            client_capture: "@DEFAULT_SOURCE@".to_string(),
            client_playback: "@DEFAULT_SINK@".to_string(),
            client_dev_rate: 48000,
            client_dev_block_ms: 20,
            client_input_wav: String::new(),
            client_output_wav: String::new(),
            client_duration_ms: 0,
            client_stream_id: 1,
            client_input_gain: 1.0,
        }
    };
}

impl Default for Params {
    fn default() -> Self {
        default_params_fields!()
    }
}

impl Params {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
        Self::from_toml(&text)
    }

    pub fn from_toml(text: &str) -> Result<Self> {
        let mut p = Params::default();
        let mut on = FxOn::default();
        p.post = default_fx();
        for (key, value) in toml::parse_flat(text)? {
            if let Some(rest) = key.strip_prefix("post_") {
                set_post(&mut p, &mut on, rest, value, &key)?;
            } else {
                set_core(&mut p, &key, value)?;
            }
        }
        let any_fx = on.reverb || on.limiter || on.gain || on.compressor || on.delay || on.lowpass;
        if any_fx && !p.post_process {
            return Err(Error::params(
                "post_* effect switches require post_process = true",
            ));
        }
        validate_fx(&p.post, p.sample_rate)?;
        p.post.reverb = on.reverb.then_some(p.post.reverb.unwrap_or_default());
        p.post.limiter = on.limiter.then_some(p.post.limiter.unwrap_or_default());
        p.post.gain_db = on.gain.then(|| p.post.gain_db.unwrap_or(0.0));
        p.post.compressor = on
            .compressor
            .then_some(p.post.compressor.unwrap_or_default());
        p.post.delay = on.delay.then_some(p.post.delay.unwrap_or_default());
        p.post.lowpass = on.lowpass.then_some(p.post.lowpass.unwrap_or_default());
        Ok(p)
    }

    pub fn validate_config(&self) -> Result<()> {
        self.validate()?;
        validate_fx(&self.post, self.sample_rate)?;
        validate_extra(self)
    }
}
