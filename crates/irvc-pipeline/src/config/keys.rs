//! TOML key dispatch for the offline config.

use irvc_core::{Error, Result};

use super::toml;
use crate::export::ExportFormat;
use crate::post_fx::{Compressor, Delay, Limiter, PostFx, Reverb};
use crate::post_lp::Lowpass;

use super::Params;

/// Which post-processing effects are switched on while the config is parsed.
#[derive(Default)]
pub(super) struct FxOn {
    pub(super) reverb: bool,
    pub(super) limiter: bool,
    pub(super) gain: bool,
    pub(super) compressor: bool,
    pub(super) delay: bool,
    pub(super) lowpass: bool,
}

pub(super) fn set_core(p: &mut Params, key: &str, v: toml::Value) -> Result<()> {
    match key {
        "pitch" => p.pitch = int_i32(v, key)?,
        "index_rate" => p.index_rate = v.into_f32(key)?,
        "f0_method" => p.f0_method = v.into_string(key)?,
        "sample_rate" => p.sample_rate = int_u32(v, key)?,
        "protect" => p.protect = v.into_f32(key)?,
        "rms_mix_rate" => p.rms_mix_rate = v.into_f32(key)?,
        "filter_radius" => p.filter_radius = int_usize(v, key)?,
        "f0_repair" => p.f0_repair = v.into_bool(key)?,
        "formant_smooth" => p.formant_smooth = v.into_f32(key)?,
        "refine_passes" => p.refine_passes = int_u32(v, key)?,
        "rnd_seed" => p.rnd_seed = int_u64(v, key)?,
        "highpass" => p.highpass = v.into_bool(key)?,
        "f0_autotune" => p.f0_autotune = v.into_bool(key)?,
        "f0_autotune_strength" => p.f0_autotune_strength = v.into_f32(key)?,
        "proposed_pitch" => p.proposed_pitch = v.into_bool(key)?,
        "proposed_pitch_threshold" => p.proposed_pitch_threshold = v.into_f32(key)?,
        "clean_audio" => p.clean_audio = v.into_bool(key)?,
        "clean_strength" => p.clean_strength = v.into_f32(key)?,
        "resample_sr" => p.resample_sr = int_u32(v, key)?,
        "export_format" => {
            p.export_format = ExportFormat::parse(&v.into_string(key)?)?;
        }
        "sid" => p.sid = v.into_i64(key)?,
        "model_dir" => p.model_dir = v.into_string(key)?,
        "model_path" => p.model_path = v.into_string(key)?,
        "index_path" => p.index_path = v.into_string(key)?,
        "rt_window_ms" => p.rt_window_ms = int_u32(v, key)?,
        "rt_hop_ms" => p.rt_hop_ms = int_u32(v, key)?,
        "rt_right_ctx_ms" => p.rt_right_ctx_ms = int_u32(v, key)?,
        "rt_front_ctx_ms" => p.rt_front_ctx_ms = int_u32(v, key)?,
        "rt_front_pad_ms" => p.rt_front_pad_ms = int_u32(v, key)?,
        "rt_block_ms" => p.rt_block_ms = int_u32(v, key)?,
        "rt_min_hop_ms" => p.rt_min_hop_ms = int_u32(v, key)?,
        "rt_max_hop_ms" => p.rt_max_hop_ms = int_u32(v, key)?,
        "rt_vad" => p.rt_vad = v.into_bool(key)?,
        "rt_vad_threshold_low" => p.rt_vad_threshold_low = v.into_f32(key)?,
        "rt_vad_threshold_high" => p.rt_vad_threshold_high = v.into_f32(key)?,
        "rt_backlog_limit_ms" => p.rt_backlog_limit_ms = v.into_f32(key)?,
        "rt_listen" => p.rt_listen = v.into_string(key)?,
        other if other.starts_with("client_") => set_client(p, other, v)?,
        other => {
            return Err(Error::params(format!("unknown config key `{other}`")));
        }
    }
    Ok(())
}

fn set_client(p: &mut Params, key: &str, v: toml::Value) -> Result<()> {
    match key {
        "client_server" => p.client_server = v.into_string(key)?,
        "client_capture" => p.client_capture = v.into_string(key)?,
        "client_playback" => p.client_playback = v.into_string(key)?,
        "client_dev_rate" => p.client_dev_rate = int_u32(v, key)?,
        "client_dev_block_ms" => p.client_dev_block_ms = int_u32(v, key)?,
        "client_input_wav" => p.client_input_wav = v.into_string(key)?,
        "client_output_wav" => p.client_output_wav = v.into_string(key)?,
        "client_duration_ms" => p.client_duration_ms = int_u64(v, key)?,
        "client_stream_id" => p.client_stream_id = int_u32(v, key)?,
        "client_input_gain" => p.client_input_gain = v.into_f32(key)?,
        other => return Err(Error::params(format!("unknown config key `{other}`"))),
    }
    Ok(())
}

pub(super) fn set_post(
    p: &mut Params,
    on: &mut FxOn,
    rest: &str,
    v: toml::Value,
    key: &str,
) -> Result<()> {
    match rest {
        "process" => p.post_process = v.into_bool(key)?,
        "reverb" => on.reverb = v.into_bool(key)?,
        "limiter" => on.limiter = v.into_bool(key)?,
        "gain" => on.gain = v.into_bool(key)?,
        "compressor" => on.compressor = v.into_bool(key)?,
        "delay" => on.delay = v.into_bool(key)?,
        "lowpass" => on.lowpass = v.into_bool(key)?,
        other => set_post_param(p, other, v, key)?,
    }
    Ok(())
}

fn set_post_param(p: &mut Params, rest: &str, v: toml::Value, key: &str) -> Result<()> {
    let f = v.into_f32(key)?;
    let (group, field) = rest
        .split_once('_')
        .ok_or_else(|| Error::params(format!("unknown config key `{key}`")))?;
    match (group, field) {
        ("reverb", "room_size") => p.post.reverb.get_or_insert_default().room_size = f,
        ("reverb", "damping") => p.post.reverb.get_or_insert_default().damping = f,
        ("reverb", "wet_level") => p.post.reverb.get_or_insert_default().wet_level = f,
        ("reverb", "dry_level") => p.post.reverb.get_or_insert_default().dry_level = f,
        ("reverb", "width") => p.post.reverb.get_or_insert_default().width = f,
        ("limiter", "threshold_db") => p.post.limiter.get_or_insert_default().threshold_db = f,
        ("limiter", "release_ms") => p.post.limiter.get_or_insert_default().release_ms = f,
        ("compressor", "threshold_db") => {
            p.post.compressor.get_or_insert_default().threshold_db = f;
        }
        ("compressor", "ratio") => p.post.compressor.get_or_insert_default().ratio = f,
        ("compressor", "attack_ms") => p.post.compressor.get_or_insert_default().attack_ms = f,
        ("compressor", "release_ms") => p.post.compressor.get_or_insert_default().release_ms = f,
        ("delay", "seconds") => p.post.delay.get_or_insert_default().delay_seconds = f,
        ("delay", "feedback") => p.post.delay.get_or_insert_default().feedback = f,
        ("delay", "mix") => p.post.delay.get_or_insert_default().mix = f,
        ("lowpass", "hz") => p.post.lowpass.get_or_insert_default().cutoff_hz = f,
        ("gain", "db") => p.post.gain_db = Some(f),
        _ => return Err(Error::params(format!("unknown config key `{key}`"))),
    }
    Ok(())
}

/// Initial effect parameter values; each effect is enabled only when its
/// `post_<name>` switch is set in the config.
pub(super) fn default_fx() -> PostFx {
    PostFx {
        reverb: Some(Reverb::default()),
        limiter: Some(Limiter::default()),
        gain_db: Some(0.0),
        compressor: Some(Compressor::default()),
        delay: Some(Delay::default()),
        lowpass: Some(Lowpass::default()),
    }
}

fn int_u32(v: toml::Value, key: &str) -> Result<u32> {
    let n = v.into_i64(key)?;
    u32::try_from(n).map_err(|_| Error::params(format!("config key `{key}` out of range: {n}")))
}

fn int_i32(v: toml::Value, key: &str) -> Result<i32> {
    let n = v.into_i64(key)?;
    i32::try_from(n).map_err(|_| Error::params(format!("config key `{key}` out of range: {n}")))
}

fn int_u64(v: toml::Value, key: &str) -> Result<u64> {
    let n = v.into_i64(key)?;
    u64::try_from(n).map_err(|_| Error::params(format!("config key `{key}` out of range: {n}")))
}

fn int_usize(v: toml::Value, key: &str) -> Result<usize> {
    let n = v.into_i64(key)?;
    usize::try_from(n).map_err(|_| Error::params(format!("config key `{key}` out of range: {n}")))
}
