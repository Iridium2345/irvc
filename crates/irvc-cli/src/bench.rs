//! `irvc-v2 bench`: per-stage synthetic-input timing + GFLOP/s on a backend.

mod args;
mod count_dev;
mod count_host;
mod feeds;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use irvc_backend::Backend;
use irvc_core::{Error, Result, Tensor};
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_pipeline::config::Params;
use irvc_pipeline::pipeline::{HopPipeline, OfflinePipeline, StageBackends};
use irvc_vulkan::VulkanBackend;

use args::{Options, Scenario, parse_options};
use count_host::Counting;

fn bench_stage(
    label: &str,
    graph: &Graph,
    feeds: &HashMap<String, Tensor>,
    backend: &dyn Backend,
    reps: usize,
) -> Result<f64> {
    let counting = Counting::new(backend);
    let _ = graph.run(feeds, &counting)?;
    let flops = counting.total();
    let mut best_ms = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let counting = Counting::new(backend);
        let t = Instant::now();
        let _ = graph.run(feeds, &counting)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if ms < best_ms {
            best_ms = ms;
        }
    }
    let gflops = flops as f64 / (best_ms / 1000.0) / 1e9;
    println!(
        "stage={label} backend={} best_ms={best_ms:.1} gflops={gflops:.1}",
        backend.kind().name()
    );
    Ok(best_ms)
}

/// Entry point for `irvc-v2 bench`.
pub fn run_bench(args: &[String]) -> Result<i32> {
    let opts = parse_options(args)?;
    let cpu = CpuBackend;
    let vk = open_backend(&opts.backend)?;
    let config_params = Params::from_file(&opts.config)?;
    let model_dir = bench_model_dir(&opts, &config_params);
    let (cv_b, f0_b, gen_b) = stage_backends(&opts.backend, &cpu, vk.as_ref());
    let cv =
        irvc_pipeline::pipeline::cached_graph(&opts.share_dir.join("vec-768-layer-12.onnx"), 42)?;
    let rmvpe = irvc_pipeline::pipeline::cached_graph(&opts.share_dir.join("rmvpe.onnx"), 42)?;
    let gen_path = irvc_pipeline::pipeline::generator_path(&model_dir, &config_params)?;
    let generator = irvc_pipeline::pipeline::cached_graph(&gen_path, 42)?;
    let cv_ms = bench_stage(
        "contentvec",
        &cv,
        &feeds::contentvec(opts.window)?,
        cv_b,
        opts.reps,
    )?;
    let r_frames = 32 * opts.rmvpe_frames.unwrap_or(opts.frames).div_ceil(32);
    let f0_ms = bench_stage("rmvpe", &rmvpe, &feeds::rmvpe(r_frames)?, f0_b, opts.reps)?;
    let gen_ms = bench_stage(
        "generator",
        &generator,
        &feeds::generator(opts.frames)?,
        gen_b,
        opts.reps,
    )?;
    if let Some(sc) = opts.scenario {
        report_scenario(sc, &opts.backend, cv_ms, f0_ms, gen_ms);
        let pipe_ms = bench_pipeline(&opts, cv_b, f0_b, gen_b)?;
        report_pipeline(sc, &opts.backend, pipe_ms);
    }
    Ok(0)
}

fn bench_model_dir(opts: &Options, params: &Params) -> PathBuf {
    if opts.model_dir_set || params.model_dir.is_empty() {
        opts.model_dir.clone()
    } else {
        PathBuf::from(&params.model_dir)
    }
}

/// Cross-hop pipeline hop wall clock on synthetic audio windows.
fn bench_pipeline(
    opts: &Options,
    cv_b: &dyn Backend,
    f0_b: &dyn Backend,
    gen_b: &dyn Backend,
) -> Result<f64> {
    let params = Params::from_file(&opts.config)?;
    let model_dir = bench_model_dir(opts, &params);
    let fixtures = irvc_pipeline::fixtures_for(&opts.config);
    let pipe = OfflinePipeline::load(&model_dir, &opts.share_dir, &fixtures, params)?;
    let backends = StageBackends {
        features: cv_b,
        f0: f0_b,
        generator: gen_b,
    };
    let hop = HopPipeline::new(&pipe);
    let win: Vec<f32> = (0..opts.window)
        .map(|k| ((k as f32) * 0.001).sin() * 0.1)
        .collect();
    let windows: Vec<Vec<f32>> = (0..opts.reps + 1).map(|_| win.clone()).collect();
    let res = hop.run(&backends, 16000, &windows)?;
    if res.done_ms.len() < 2 {
        return Err(Error::params("pipeline bench needs at least 2 hops"));
    }
    // Steady-state hop: mean of completion intervals after the first hop.
    let mut total = 0.0f64;
    for i in 1..res.done_ms.len() {
        total += res.done_ms[i] - res.done_ms[i - 1];
    }
    Ok(total / (res.done_ms.len() - 1) as f64)
}

/// Stage-level hop budget (ms) per backend; the numbers match `docs/spec.md`.
pub(super) fn stage_budget(backend: &str) -> f64 {
    match backend {
        "cpu" => 200.0,
        _ => 90.0,
    }
}

/// Cross-hop pipeline hop budget (ms) per backend; matches `docs/spec.md`.
pub(super) fn pipeline_budget(backend: &str) -> f64 {
    match backend {
        "cpu" => 180.0,
        _ => 50.0,
    }
}

fn report_pipeline(sc: Scenario, backend: &str, hop_ms: f64) {
    let budget_ms = pipeline_budget(backend);
    let rtf = hop_ms / sc.hop_ms;
    let verdict = if hop_ms <= budget_ms {
        "pass"
    } else {
        "over-budget"
    };
    println!(
        "pipeline backend={backend} pipe_hop_ms={hop_ms:.1} budget_ms={budget_ms:.1} \
         pipe_rtf={rtf:.3} pipe_gate={verdict}"
    );
}

fn open_backend(name: &str) -> Result<Option<VulkanBackend>> {
    match name {
        "cpu" => Ok(None),
        "vulkan" | "hybrid" => Ok(Some(VulkanBackend::new()?)),
        "auto" => match VulkanBackend::new() {
            Ok(v) => Ok(Some(v)),
            Err(e) => {
                eprintln!("auto: vulkan unavailable ({e}); using cpu");
                Ok(None)
            }
        },
        other => Err(Error::params(format!("unknown backend `{other}`"))),
    }
}

fn stage_backends<'a>(
    name: &str,
    cpu: &'a CpuBackend,
    vk: Option<&'a VulkanBackend>,
) -> (&'a dyn Backend, &'a dyn Backend, &'a dyn Backend) {
    match (name, vk) {
        (_, None) => (cpu, cpu, cpu),
        ("vulkan", Some(v)) => (v, v, v),
        (_, Some(v)) => (cpu, cpu, v),
    }
}

fn report_scenario(sc: Scenario, backend: &str, cv_ms: f64, f0_ms: f64, gen_ms: f64) {
    let front = cv_ms.max(f0_ms);
    let hop_ms = front + gen_ms;
    let budget_ms = stage_budget(backend);
    let rtf = hop_ms / sc.hop_ms;
    let verdict = if hop_ms <= budget_ms {
        "pass"
    } else {
        "over-budget"
    };
    println!(
        "scenario={} backend={} window={} frames={} rmvpe_frames={} hop_ms={hop_ms:.1} \
         front_ms={front:.1} generator_ms={gen_ms:.1} budget_ms={budget_ms:.1} rtf={rtf:.3} gate={verdict}",
        sc.name, backend, sc.window, sc.frames, sc.rmvpe_frames
    );
}
