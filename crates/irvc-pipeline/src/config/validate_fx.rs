//! Post-effect (FX) parameter validation.

use irvc_core::{Error, Result};

use crate::post_fx::PostFx;

pub(super) fn unit(value: f32, name: &str) -> Result<()> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(Error::params(format!("{name} {value} out of [0,1]")))
    }
}

fn validate_reverb(fx: &PostFx) -> Result<()> {
    if let Some(r) = &fx.reverb {
        unit(r.room_size, "post_reverb_room_size")?;
        unit(r.damping, "post_reverb_damping")?;
        unit(r.wet_level, "post_reverb_wet_level")?;
        unit(r.dry_level, "post_reverb_dry_level")?;
        unit(r.width, "post_reverb_width")?;
    }
    Ok(())
}

fn validate_limiter_gain(fx: &PostFx) -> Result<()> {
    if let Some(l) = &fx.limiter {
        if !l.threshold_db.is_finite() {
            return Err(Error::params("post_limiter_threshold_db must be finite"));
        }
        if l.release_ms < 0.0 || !l.release_ms.is_finite() {
            return Err(Error::params(format!(
                "post_limiter_release_ms {} must be >= 0",
                l.release_ms
            )));
        }
    }
    if let Some(db) = fx.gain_db
        && !db.is_finite()
    {
        return Err(Error::params("post_gain_db must be finite"));
    }
    Ok(())
}

fn validate_dynamics(fx: &PostFx) -> Result<()> {
    if let Some(c) = &fx.compressor {
        if !c.threshold_db.is_finite() {
            return Err(Error::params("post_compressor_threshold_db must be finite"));
        }
        if c.ratio < 1.0 || !c.ratio.is_finite() {
            return Err(Error::params(format!(
                "post_compressor_ratio {} must be >= 1",
                c.ratio
            )));
        }
        if c.attack_ms < 0.0 || c.release_ms < 0.0 {
            return Err(Error::params(
                "post_compressor attack_ms/release_ms must be >= 0",
            ));
        }
    }
    if let Some(d) = &fx.delay {
        if d.delay_seconds < 0.0 || !d.delay_seconds.is_finite() {
            return Err(Error::params("post_delay_seconds must be >= 0"));
        }
        unit(d.feedback, "post_delay_feedback")?;
        unit(d.mix, "post_delay_mix")?;
    }
    Ok(())
}

fn validate_lowpass(fx: &PostFx, sample_rate: u32) -> Result<()> {
    if let Some(lp) = &fx.lowpass {
        let nyq = sample_rate as f32 / 2.0;
        if !(lp.cutoff_hz > 0.0 && lp.cutoff_hz.is_finite() && lp.cutoff_hz < nyq) {
            return Err(Error::params(format!(
                "post_lowpass_hz {} must be > 0 and < sample_rate/2 ({nyq})",
                lp.cutoff_hz
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_fx(fx: &PostFx, sample_rate: u32) -> Result<()> {
    validate_reverb(fx)?;
    validate_limiter_gain(fx)?;
    validate_dynamics(fx)?;
    validate_lowpass(fx, sample_rate)
}
