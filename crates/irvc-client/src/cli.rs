//! Options of `irvc-v2-client`, read from the shared flat TOML config
//! (`client_*` keys plus `sample_rate` and `rt_block_ms`).

use std::path::PathBuf;

use irvc_core::{Error, Result};
use irvc_pipeline::config::Params;

/// Client options; defaults mirror the `client_*` TOML keys.
#[derive(Debug, Clone, PartialEq)]
pub struct ClientOpts {
    pub server: String,
    pub capture: Option<String>,
    pub playback: Option<String>,
    pub sample_rate: u32,
    pub block_ms: u32,
    pub dev_rate: u32,
    pub dev_block_ms: u32,
    pub input_wav: Option<PathBuf>,
    pub output_wav: Option<PathBuf>,
    pub duration_ms: Option<u64>,
    pub stream_id: u32,
    pub input_gain: f32,
}

impl Default for ClientOpts {
    fn default() -> Self {
        Self::from_params(&Params::default()).expect("default client options")
    }
}

impl ClientOpts {
    /// Map the shared config onto client options: empty device/wav strings and
    /// a zero duration mean "unset"; sample rate and block length come from
    /// the server-side keys so both ends stay aligned.
    pub fn from_params(p: &Params) -> Result<Self> {
        let non_empty = |s: &str| -> Option<String> {
            if s.is_empty() {
                None
            } else {
                Some(s.to_string())
            }
        };
        let path = |s: &str| -> Option<PathBuf> {
            if s.is_empty() {
                None
            } else {
                Some(PathBuf::from(s))
            }
        };
        let o = Self {
            server: p.client_server.clone(),
            capture: non_empty(&p.client_capture),
            playback: non_empty(&p.client_playback),
            sample_rate: p.sample_rate,
            block_ms: p.rt_block_ms,
            dev_rate: p.client_dev_rate,
            dev_block_ms: p.client_dev_block_ms,
            input_wav: path(&p.client_input_wav),
            output_wav: path(&p.client_output_wav),
            duration_ms: (p.client_duration_ms > 0).then_some(p.client_duration_ms),
            stream_id: p.client_stream_id,
            input_gain: p.client_input_gain,
        };
        validate(&o)?;
        Ok(o)
    }
}

fn validate(o: &ClientOpts) -> Result<()> {
    for (name, v) in [
        ("sample_rate", o.sample_rate),
        ("block_ms", o.block_ms),
        ("client_dev_rate", o.dev_rate),
        ("client_dev_block_ms", o.dev_block_ms),
    ] {
        if v == 0 {
            return Err(Error::params(format!("{name} must be > 0")));
        }
    }
    if !(o.input_gain > 0.0 && o.input_gain.is_finite()) {
        return Err(Error::params(format!(
            "client_input_gain {} must be > 0 and finite",
            o.input_gain
        )));
    }
    Ok(())
}

/// Parse `irvc-v2-client` arguments: only `--config <toml>` is accepted; all
/// options come from the TOML file (default `irvc-v2.toml` via
/// [`irvc_pipeline::config_path`]).
pub fn parse_args(args: &[String]) -> Result<ClientOpts> {
    let mut config: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| Error::params("missing value for `--config`"))?;
                if config.is_some() {
                    return Err(Error::params("duplicate option `--config`"));
                }
                config = Some(PathBuf::from(v));
            }
            other => return Err(Error::params(format!("unknown option `{other}`"))),
        }
        i += 1;
    }
    let path = config.unwrap_or_else(irvc_pipeline::config_path);
    let p = Params::from_file(&path)?;
    p.validate_config()?;
    ClientOpts::from_params(&p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_params_default() {
        let o = ClientOpts::default();
        let p = Params::default();
        let q = ClientOpts::from_params(&p).expect("map");
        assert_eq!(o, q);
    }
}
