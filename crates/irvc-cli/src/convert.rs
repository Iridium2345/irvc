//! `irvc-v2 convert`: argument parsing and offline conversion driver.

use std::path::{Path, PathBuf};
use std::time::Instant;

use irvc_core::{Error, Result};
use irvc_cpu::CpuBackend;
use irvc_pipeline::config::Params;
use irvc_pipeline::pipeline::{OfflinePipeline, StageBackends};
use irvc_pipeline::wav;
use irvc_vulkan::VulkanBackend;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackendChoice {
    Cpu,
    Vulkan,
    Hybrid,
    Auto,
}

impl BackendChoice {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "cpu" => Ok(Self::Cpu),
            "vulkan" => Ok(Self::Vulkan),
            "hybrid" => Ok(Self::Hybrid),
            "auto" => Ok(Self::Auto),
            other => Err(Error::params(format!("unknown backend `{other}`"))),
        }
    }
}

#[derive(Default)]
struct ConvertArgs {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    share_dir: Option<PathBuf>,
    config: Option<PathBuf>,
    backend: Option<String>,
    index_rate: Option<f32>,
    protect: Option<f32>,
    pitch: Option<i32>,
    rms_mix_rate: Option<f32>,
    filter_radius: Option<usize>,
    rnd_seed: Option<u64>,
}

fn parse_convert_args(args: &[String]) -> Result<ConvertArgs> {
    let mut out = ConvertArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        let key = args[i].as_str();
        let mut val = || -> Result<&String> {
            i += 1;
            args.get(i)
                .ok_or_else(|| Error::params(format!("missing value for `{key}`")))
        };
        match key {
            "--input" => out.input = Some(PathBuf::from(val()?)),
            "--output" => out.output = Some(PathBuf::from(val()?)),
            "--model-dir" => out.model_dir = Some(PathBuf::from(val()?)),
            "--share-dir" => out.share_dir = Some(PathBuf::from(val()?)),
            "--params" => return Err(Error::params("--params was replaced by --config <toml>")),
            "--config" => out.config = Some(PathBuf::from(val()?)),
            "--backend" => out.backend = Some(val()?.clone()),
            "--index-rate" => out.index_rate = Some(parse_f32(val()?, key)?),
            "--protect" => out.protect = Some(parse_f32(val()?, key)?),
            "--pitch" => out.pitch = Some(parse_i32(val()?, key)?),
            "--rms-mix-rate" => out.rms_mix_rate = Some(parse_f32(val()?, key)?),
            "--filter-radius" => out.filter_radius = Some(parse_usize(val()?, key)?),
            "--rnd-seed" => out.rnd_seed = Some(parse_u64(val()?, key)?),
            other => return Err(Error::params(format!("unknown option `{other}`"))),
        }
        i += 1;
    }
    Ok(out)
}

fn parse_f32(s: &str, key: &str) -> Result<f32> {
    s.parse()
        .map_err(|_| Error::params(format!("bad value for {key}: {s}")))
}
fn parse_i32(s: &str, key: &str) -> Result<i32> {
    s.parse()
        .map_err(|_| Error::params(format!("bad value for {key}: {s}")))
}
fn parse_usize(s: &str, key: &str) -> Result<usize> {
    s.parse()
        .map_err(|_| Error::params(format!("bad value for {key}: {s}")))
}
fn parse_u64(s: &str, key: &str) -> Result<u64> {
    s.parse()
        .map_err(|_| Error::params(format!("bad value for {key}: {s}")))
}

fn default_config_path() -> PathBuf {
    std::env::var("IRVC_V2_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("irvc-v2.toml"))
}

fn default_dir(env: &str, fallback: &str) -> PathBuf {
    std::env::var(env)
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(fallback))
}

pub(crate) fn run_convert(args: &[String]) -> Result<i32> {
    let a = parse_convert_args(args)?;
    let input = a
        .input
        .clone()
        .ok_or_else(|| Error::params("convert requires --input <wav>"))?;
    let output = a
        .output
        .clone()
        .ok_or_else(|| Error::params("convert requires --output <wav>"))?;
    let config_path = a.config.clone().unwrap_or_else(default_config_path);
    let params = load_params(&config_path, &a)?;
    let model_dir = a.model_dir.clone().unwrap_or_else(|| {
        if params.model_dir.is_empty() {
            default_dir("IRVC_V2_MODEL_DIR", "../output_model/onnx/linxi")
        } else {
            PathBuf::from(&params.model_dir)
        }
    });
    let share_dir = a
        .share_dir
        .clone()
        .unwrap_or_else(|| default_dir("IRVC_V2_SHARE_DIR", "../deploy/onnx-e2e"));
    let choice = match &a.backend {
        Some(s) => BackendChoice::parse(s)?,
        None => BackendChoice::Auto,
    };
    let vk = open_vulkan(choice)?;
    let fixtures_dir = irvc_pipeline::fixtures_for(&config_path);
    let (sr, samples) = wav::read_wav(&input)?;
    let t0 = Instant::now();
    let pipeline = OfflinePipeline::load(&model_dir, &share_dir, &fixtures_dir, params.clone())?;
    let cpu = CpuBackend;
    let (resolved, backends) = resolved_backends(choice, &cpu, vk.as_ref())?;
    let result = pipeline.convert(&backends, sr, &samples)?;
    let bytes =
        irvc_pipeline::export::encode(params.export_format, result.sample_rate, &result.samples)?;
    std::fs::write(&output, &bytes).map_err(|e| Error::io(format!("{}: {e}", output.display())))?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let audio_secs = result.samples.len() as f64 / result.sample_rate as f64;
    let rtf = total_ms / 1000.0 / audio_secs;
    println!(
        "ok: rtf={rtf:.3} total_ms={total_ms:.1} backend={} output={}",
        resolved.name(),
        output.display()
    );
    Ok(0)
}

fn load_params(path: &Path, a: &ConvertArgs) -> Result<Params> {
    let mut params = Params::from_file(path)?;
    if let Some(v) = a.index_rate {
        params.index_rate = v;
    }
    if let Some(v) = a.protect {
        params.protect = v;
    }
    if let Some(v) = a.pitch {
        params.pitch = v;
    }
    if let Some(v) = a.rms_mix_rate {
        params.rms_mix_rate = v;
    }
    if let Some(v) = a.filter_radius {
        params.filter_radius = v;
    }
    if let Some(v) = a.rnd_seed {
        params.rnd_seed = v;
    }
    params.validate_config()?;
    Ok(params)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Resolved {
    Cpu,
    Vulkan,
    Hybrid,
}

impl Resolved {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
            Self::Hybrid => "hybrid",
        }
    }
}

fn open_vulkan(choice: BackendChoice) -> Result<Option<VulkanBackend>> {
    match choice {
        BackendChoice::Cpu => Ok(None),
        BackendChoice::Vulkan | BackendChoice::Hybrid => Ok(Some(VulkanBackend::new()?)),
        BackendChoice::Auto => match VulkanBackend::new() {
            Ok(vk) => {
                eprintln!(
                    "auto: selecting hybrid backend on vulkan device `{}`",
                    vk.device_name()?
                );
                Ok(Some(vk))
            }
            Err(e) => {
                eprintln!("auto: vulkan unavailable ({e}); selecting cpu");
                Ok(None)
            }
        },
    }
}

fn resolved_backends<'a>(
    choice: BackendChoice,
    cpu: &'a CpuBackend,
    vk: Option<&'a VulkanBackend>,
) -> Result<(Resolved, StageBackends<'a>)> {
    let resolved = match (choice, vk) {
        (BackendChoice::Cpu, _) | (_, None) => Resolved::Cpu,
        (BackendChoice::Vulkan, Some(_)) => Resolved::Vulkan,
        (BackendChoice::Hybrid, Some(_)) | (BackendChoice::Auto, Some(_)) => Resolved::Hybrid,
    };
    let backends = match (resolved, vk) {
        (Resolved::Cpu, _) => StageBackends {
            features: cpu,
            f0: cpu,
            generator: cpu,
        },
        (Resolved::Hybrid, Some(vk)) => StageBackends {
            features: cpu,
            f0: cpu,
            generator: vk,
        },
        (Resolved::Vulkan, Some(vk)) => StageBackends {
            features: vk,
            f0: vk,
            generator: vk,
        },
        (_, None) => return Err(Error::backend("resolved backend requires a Vulkan device")),
    };
    Ok((resolved, backends))
}
