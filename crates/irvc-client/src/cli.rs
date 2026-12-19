//! Command-line options of `irvc-v2-client`.

use std::path::PathBuf;

use irvc_core::{Error, Result};

/// Client options; defaults match the server's `rt_block_ms` and model rate.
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
}

impl Default for ClientOpts {
    fn default() -> Self {
        Self {
            server: "127.0.0.1:17600".to_string(),
            capture: None,
            playback: None,
            sample_rate: 40000,
            block_ms: 50,
            dev_rate: 48000,
            dev_block_ms: 20,
            input_wav: None,
            output_wav: None,
            duration_ms: None,
            stream_id: 1,
        }
    }
}

/// Parse `irvc-v2-client` arguments into [`ClientOpts`].
pub fn parse_args(args: &[String]) -> Result<ClientOpts> {
    let mut o = ClientOpts::default();
    let mut i = 0usize;
    while i < args.len() {
        let key = args[i].as_str();
        let val = |i: &mut usize| -> Result<&String> {
            *i += 1;
            args.get(*i)
                .ok_or_else(|| Error::params(format!("missing value for `{key}`")))
        };
        match key {
            "--server" => o.server = val(&mut i)?.clone(),
            "--capture" => o.capture = Some(val(&mut i)?.clone()),
            "--playback" => o.playback = Some(val(&mut i)?.clone()),
            "--sample-rate" => o.sample_rate = int_u32(val(&mut i)?, key)?,
            "--block-ms" => o.block_ms = int_u32(val(&mut i)?, key)?,
            "--dev-rate" => o.dev_rate = int_u32(val(&mut i)?, key)?,
            "--dev-block-ms" => o.dev_block_ms = int_u32(val(&mut i)?, key)?,
            "--input-wav" => o.input_wav = Some(PathBuf::from(val(&mut i)?)),
            "--output-wav" => o.output_wav = Some(PathBuf::from(val(&mut i)?)),
            "--duration-ms" => o.duration_ms = Some(int_u64(val(&mut i)?, key)?),
            "--stream-id" => o.stream_id = int_u32(val(&mut i)?, key)?,
            other => return Err(Error::params(format!("unknown option `{other}`"))),
        }
        i += 1;
    }
    validate(&o)?;
    Ok(o)
}

fn validate(o: &ClientOpts) -> Result<()> {
    for (name, v) in [
        ("sample-rate", o.sample_rate),
        ("block-ms", o.block_ms),
        ("dev-rate", o.dev_rate),
        ("dev-block-ms", o.dev_block_ms),
    ] {
        if v == 0 {
            return Err(Error::params(format!("{name} must be > 0")));
        }
    }
    Ok(())
}

fn int_u32(s: &str, key: &str) -> Result<u32> {
    s.parse()
        .map_err(|_| Error::params(format!("bad value for {key}: {s}")))
}

fn int_u64(s: &str, key: &str) -> Result<u64> {
    s.parse()
        .map_err(|_| Error::params(format!("bad value for {key}: {s}")))
}
