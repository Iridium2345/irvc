//! Parameter validation for the TOML config.

use irvc_core::{Error, Result};

use super::Params;
use super::validate_fx::unit;

pub(super) fn validate_extra(p: &Params) -> Result<()> {
    if !(0.0..=1.0).contains(&p.f0_autotune_strength) {
        return Err(Error::params(format!(
            "f0_autotune_strength {} out of [0,1]",
            p.f0_autotune_strength
        )));
    }
    if !(p.proposed_pitch_threshold > 0.0 && p.proposed_pitch_threshold.is_finite()) {
        return Err(Error::params(format!(
            "proposed_pitch_threshold {} must be > 0",
            p.proposed_pitch_threshold
        )));
    }
    if !(0.0..=1.0).contains(&p.clean_strength) {
        return Err(Error::params(format!(
            "clean_strength {} out of [0,1]",
            p.clean_strength
        )));
    }
    if p.resample_sr != 0 && p.resample_sr < 16000 {
        return Err(Error::params(format!(
            "resample_sr {} must be 0 or >= 16000",
            p.resample_sr
        )));
    }
    if p.sid < 0 {
        return Err(Error::params(format!("sid {} must be >= 0", p.sid)));
    }
    unit(p.formant_smooth, "formant_smooth")?;
    if p.refine_passes > 5 {
        return Err(Error::params(format!(
            "refine_passes {} must be <= 5",
            p.refine_passes
        )));
    }
    validate_realtime(p)?;
    if p.client_dev_rate == 0 {
        return Err(Error::params("client_dev_rate must be > 0"));
    }
    if p.client_dev_block_ms == 0 {
        return Err(Error::params("client_dev_block_ms must be > 0"));
    }
    if !(p.client_input_gain > 0.0 && p.client_input_gain.is_finite()) {
        return Err(Error::params(format!(
            "client_input_gain {} must be > 0 and finite",
            p.client_input_gain
        )));
    }
    Ok(())
}

fn validate_realtime(p: &Params) -> Result<()> {
    validate_rt_window(p)?;
    validate_rt_front(p)?;
    validate_rt_vad(p)
}

fn validate_rt_window(p: &Params) -> Result<()> {
    if p.rt_window_ms < 10 {
        return Err(Error::params(format!(
            "rt_window_ms {} must be >= 10",
            p.rt_window_ms
        )));
    }
    if p.rt_hop_ms == 0 || p.rt_hop_ms > p.rt_window_ms {
        return Err(Error::params(format!(
            "rt_hop_ms {} must be in 1..=rt_window_ms ({})",
            p.rt_hop_ms, p.rt_window_ms
        )));
    }
    if p.rt_block_ms == 0 {
        return Err(Error::params("rt_block_ms must be > 0"));
    }
    if !p.rt_right_ctx_ms.is_multiple_of(10) {
        return Err(Error::params(format!(
            "rt_right_ctx_ms {} must be a multiple of 10",
            p.rt_right_ctx_ms
        )));
    }
    let max_hop = if p.rt_max_hop_ms > 0 {
        p.rt_max_hop_ms
    } else {
        p.rt_hop_ms
    };
    if max_hop as u64 + p.rt_right_ctx_ms as u64 >= p.rt_window_ms as u64 {
        return Err(Error::params(format!(
            "rt_hop_ms {} + rt_right_ctx_ms {} must be < rt_window_ms {}",
            max_hop, p.rt_right_ctx_ms, p.rt_window_ms
        )));
    }
    if p.rt_min_hop_ms > 0 || p.rt_max_hop_ms > 0 {
        if p.rt_min_hop_ms == 0 || p.rt_min_hop_ms > p.rt_max_hop_ms {
            return Err(Error::params(format!(
                "dynamic hop range invalid: min {} max {}",
                p.rt_min_hop_ms, p.rt_max_hop_ms
            )));
        }
        if p.rt_max_hop_ms > p.rt_window_ms {
            return Err(Error::params(format!(
                "rt_max_hop_ms {} exceeds rt_window_ms {}",
                p.rt_max_hop_ms, p.rt_window_ms
            )));
        }
    }
    Ok(())
}

fn validate_rt_front(p: &Params) -> Result<()> {
    if p.rt_front_pad_ms > 0 {
        if p.rt_front_ctx_ms > 0 {
            return Err(Error::params(
                "rt_front_pad_ms cannot be combined with rt_front_ctx_ms",
            ));
        }
        let mult = p.rt_window_ms.is_multiple_of(10) && p.rt_hop_ms.is_multiple_of(10);
        if p.rt_front_pad_ms < 20 || !p.rt_front_pad_ms.is_multiple_of(10) || !mult {
            return Err(Error::params(format!(
                "rt_front_pad_ms {} must be >= 20, multiples of 10 with window {} hop {}",
                p.rt_front_pad_ms, p.rt_window_ms, p.rt_hop_ms
            )));
        }
    }
    if p.rt_front_ctx_ms == 0 {
        return Ok(());
    }
    if !p.rt_front_ctx_ms.is_multiple_of(10)
        || !p.rt_window_ms.is_multiple_of(10)
        || !p.rt_hop_ms.is_multiple_of(10)
    {
        return Err(Error::params(format!(
            "rt_front_ctx_ms {} / rt_window_ms {} / rt_hop_ms {} must be multiples of 10",
            p.rt_front_ctx_ms, p.rt_window_ms, p.rt_hop_ms
        )));
    }
    if p.rt_min_hop_ms > 0 || p.rt_max_hop_ms > 0 {
        return Err(Error::params(
            "rt_front_ctx_ms requires fixed rt_hop_ms (dynamic hop range not supported)",
        ));
    }
    let span = p.rt_front_ctx_ms as u64 + p.rt_hop_ms as u64;
    if span >= p.rt_window_ms as u64 {
        return Err(Error::params(format!(
            "rt_front_ctx_ms {} + rt_hop_ms {} must be < rt_window_ms {}",
            p.rt_front_ctx_ms, p.rt_hop_ms, p.rt_window_ms
        )));
    }
    Ok(())
}

fn validate_rt_vad(p: &Params) -> Result<()> {
    if !(p.rt_vad_threshold_low > 1.0
        && p.rt_vad_threshold_low < p.rt_vad_threshold_high
        && p.rt_vad_threshold_high.is_finite())
    {
        return Err(Error::params(format!(
            "rt_vad thresholds invalid: low {} high {} (multiples of the noise floor, low > 1)",
            p.rt_vad_threshold_low, p.rt_vad_threshold_high
        )));
    }
    if !(p.rt_backlog_limit_ms > 0.0 && p.rt_backlog_limit_ms.is_finite()) {
        return Err(Error::params(format!(
            "rt_backlog_limit_ms {} must be > 0",
            p.rt_backlog_limit_ms
        )));
    }
    Ok(())
}

impl Params {
    pub(super) fn validate(&self) -> Result<()> {
        unit(self.index_rate, "index_rate")?;
        unit(self.protect, "protect")?;
        unit(self.rms_mix_rate, "rms_mix_rate")?;
        if self.filter_radius >= 3 && self.filter_radius.is_multiple_of(2) {
            return Err(Error::params(format!(
                "filter_radius {} must be odd when >= 3",
                self.filter_radius
            )));
        }
        if self.f0_method != "rmvpe" {
            return Err(Error::params(format!(
                "unsupported f0_method `{}` (only rmvpe)",
                self.f0_method
            )));
        }
        Ok(())
    }
}
