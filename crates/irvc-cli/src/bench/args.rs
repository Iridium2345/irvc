//! Command-line option parsing for the `irvc-v2 bench` command.

use std::path::PathBuf;

use irvc_core::{Error, Result};

/// Bench scenario: which window shapes to use and what the hop budget is.
#[derive(Clone, Copy)]
pub(super) struct Scenario {
    pub(super) name: &'static str,
    pub(super) window: usize,
    pub(super) frames: usize,
    pub(super) rmvpe_frames: usize,
    pub(super) hop_ms: f64,
}

impl Scenario {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "realtime" => Ok(Self {
                name: "realtime",
                window: 5280,
                frames: 34,
                rmvpe_frames: 64,
                hop_ms: 330.0,
            }),
            other => Err(Error::params(format!("unknown scenario `{other}`"))),
        }
    }
}

pub(super) struct Options {
    pub(super) model_dir: PathBuf,
    pub(super) model_dir_set: bool,
    pub(super) share_dir: PathBuf,
    pub(super) config: PathBuf,
    pub(super) backend: String,
    pub(super) scenario: Option<Scenario>,
    pub(super) window: usize,
    pub(super) frames: usize,
    pub(super) rmvpe_frames: Option<usize>,
    pub(super) reps: usize,
}

pub(super) fn parse_options(args: &[String]) -> Result<Options> {
    let mut opts = Options {
        model_dir: default_dir("IRVC_V2_MODEL_DIR", "../output_model/onnx/linxi"),
        model_dir_set: false,
        share_dir: default_dir("IRVC_V2_SHARE_DIR", "../deploy/onnx-e2e"),
        config: default_dir("IRVC_V2_CONFIG", "irvc-v2.toml"),
        backend: "cpu".to_string(),
        scenario: None,
        window: 16000,
        frames: 64,
        rmvpe_frames: None,
        reps: 3,
    };
    let mut i = 0usize;
    while i < args.len() {
        parse_option(&mut opts, args, &mut i)?;
        i += 1;
    }
    apply_scenario(&mut opts, args);
    Ok(opts)
}

fn parse_option(opts: &mut Options, args: &[String], i: &mut usize) -> Result<()> {
    match args[*i].as_str() {
        "--model-dir" => {
            opts.model_dir = arg_val(args, i, "--model-dir")?.into();
            opts.model_dir_set = true;
        }
        "--share-dir" => opts.share_dir = arg_val(args, i, "--share-dir")?.into(),
        "--params" => return Err(Error::params("--params was replaced by --config <toml>")),
        "--config" => opts.config = arg_val(args, i, "--config")?.into(),
        "--backend" => opts.backend = arg_val(args, i, "--backend")?.clone(),
        "--scenario" => opts.scenario = Some(Scenario::parse(arg_val(args, i, "--scenario")?)?),
        "--window-samples" => opts.window = parse_arg(args, i, "--window-samples")?,
        "--frames" => opts.frames = parse_arg(args, i, "--frames")?,
        "--rmvpe-frames" => opts.rmvpe_frames = Some(parse_arg(args, i, "--rmvpe-frames")?),
        "--reps" => opts.reps = parse_arg(args, i, "--reps")?,
        other => return Err(Error::params(format!("unknown option `{other}`"))),
    }
    Ok(())
}

fn apply_scenario(opts: &mut Options, args: &[String]) {
    if let Some(sc) = opts.scenario {
        opts.window = sc.window;
        opts.frames = sc.frames;
        opts.rmvpe_frames = Some(sc.rmvpe_frames);
        if !args.iter().any(|a| a == "--reps") {
            opts.reps = 5;
        }
    }
}

fn parse_arg<T: std::str::FromStr>(args: &[String], i: &mut usize, key: &str) -> Result<T> {
    arg_val(args, i, key)?
        .parse()
        .map_err(|_| Error::params(format!("bad {key}")))
}

fn arg_val<'a>(args: &'a [String], i: &mut usize, key: &str) -> Result<&'a String> {
    *i += 1;
    args.get(*i)
        .ok_or_else(|| Error::params(format!("missing value for `{key}`")))
}

fn default_dir(env: &str, fallback: &str) -> PathBuf {
    std::env::var(env)
        .map(PathBuf::from)
        .unwrap_or_else(|_| fallback.into())
}
