//! Offline parameters (`params.json`) and model metadata (`model.toml`) parsing.

mod json;
mod toml;

pub use toml::ModelMeta;

use std::path::Path;

use irvc_core::{Error, Result};

/// Offline conversion parameters (fixtures/golden/params.json schema).
#[derive(Debug, Clone)]
pub struct Params {
    pub pitch: i32,
    pub index_rate: f32,
    pub f0_method: String,
    pub sample_rate: u32,
    pub protect: f32,
    pub rms_mix_rate: f32,
    pub filter_radius: usize,
    pub rnd_seed: u64,
}

impl Params {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let map = json::parse_flat_json(text)?;
        let get = |key: &str| -> Result<&str> {
            map.iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .ok_or_else(|| Error::params(format!("params missing key `{key}`")))
        };
        let pitch: i32 = get("pitch")?
            .parse()
            .map_err(|_| Error::params("params `pitch` is not an integer"))?;
        let index_rate = json::parse_f32(get("index_rate")?, "index_rate")?;
        let sample_rate: u32 = get("sample_rate")?
            .parse()
            .map_err(|_| Error::params("params `sample_rate` is not an integer"))?;
        let protect = json::parse_f32(get("protect")?, "protect")?;
        let rms_mix_rate = json::parse_f32(get("rms_mix_rate")?, "rms_mix_rate")?;
        let filter_radius: usize = get("filter_radius")?
            .parse()
            .map_err(|_| Error::params("params `filter_radius` is not an integer"))?;
        let rnd_seed: u64 = get("rnd_seed")?
            .parse()
            .map_err(|_| Error::params("params `rnd_seed` is not an integer"))?;
        let f0_method = get("f0_method")?.to_string();
        Self::validate(index_rate, protect, rms_mix_rate, filter_radius, &f0_method)?;
        Ok(Self {
            pitch,
            index_rate,
            f0_method,
            sample_rate,
            protect,
            rms_mix_rate,
            filter_radius,
            rnd_seed,
        })
    }

    pub fn validate_config(&self) -> Result<()> {
        Self::validate(
            self.index_rate,
            self.protect,
            self.rms_mix_rate,
            self.filter_radius,
            &self.f0_method,
        )
    }

    fn validate(
        index_rate: f32,
        protect: f32,
        rms_mix_rate: f32,
        filter_radius: usize,
        f0_method: &str,
    ) -> Result<()> {
        if !(0.0..=1.0).contains(&index_rate) {
            return Err(Error::params(format!(
                "index_rate {index_rate} out of [0,1]"
            )));
        }
        if !(0.0..=1.0).contains(&protect) {
            return Err(Error::params(format!("protect {protect} out of [0,1]")));
        }
        if !(0.0..=1.0).contains(&rms_mix_rate) {
            return Err(Error::params(format!(
                "rms_mix_rate {rms_mix_rate} out of [0,1]"
            )));
        }
        if filter_radius >= 3 && filter_radius.is_multiple_of(2) {
            return Err(Error::params(format!(
                "filter_radius {filter_radius} must be odd when >= 3"
            )));
        }
        if f0_method != "rmvpe" {
            return Err(Error::params(format!(
                "unsupported f0_method `{f0_method}` (only rmvpe)"
            )));
        }
        Ok(())
    }
}
