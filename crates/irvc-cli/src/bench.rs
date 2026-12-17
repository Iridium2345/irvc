//! `irvc-v2 bench`: per-stage synthetic-input timing + GFLOP/s on a backend.

mod args;
mod count_dev;
mod count_host;
mod feeds;

use std::collections::HashMap;
use std::time::Instant;

use irvc_backend::Backend;
use irvc_core::{Error, Result, Tensor};
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_vulkan::VulkanBackend;

use args::{Scenario, parse_options};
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
    let (cv_b, f0_b, gen_b) = stage_backends(&opts.backend, &cpu, vk.as_ref());
    let cv = Graph::from_file(&opts.share_dir.join("vec-768-layer-12.onnx"), 42)?;
    let rmvpe = Graph::from_file(&opts.share_dir.join("rmvpe.onnx"), 42)?;
    let generator = Graph::from_file(&opts.model_dir.join("linxi.onnx"), 42)?;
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
    }
    Ok(0)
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
    let budget_ms = match backend {
        "cpu" => sc.hop_ms,
        _ => sc.hop_ms / 2.0,
    };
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
