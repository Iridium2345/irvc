//! Incremental front reuse test (needs models): with `rt_front_ctx_ms > 0`
//! the session keeps rolling front rows and the output stays close to the
//! full-window front output.

use std::path::PathBuf;
use std::time::Instant;

use irvc_core::Result;
use irvc_cpu::CpuBackend;
use irvc_pipeline::config::Params;
use irvc_pipeline::metrics::pearson_r;
use irvc_pipeline::pipeline::{OfflinePipeline, StageBackends};
use irvc_pipeline::realtime::engine::{EngineConfig, StreamEngine};
use irvc_pipeline::realtime::state::Session;
use irvc_pipeline::{config_path, fixtures_for, model_dir, require, resample, share_dir, wav};
use irvc_vulkan::VulkanBackend;

fn audio_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../real-test.wav")
}

fn envelope(x: &[f32], frame: usize) -> Vec<f32> {
    x.chunks(frame)
        .map(|c| {
            let s: f64 = c.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            (s / c.len() as f64).sqrt() as f32
        })
        .collect()
}

fn run(p: &Params, input: &[f32]) -> Result<(Vec<f32>, usize, u64, usize)> {
    let cfg_path = config_path();
    let pipe = OfflinePipeline::load(
        &model_dir(),
        &share_dir(),
        &fixtures_for(&cfg_path),
        p.clone(),
    )?;
    let cpu = CpuBackend;
    let vk = VulkanBackend::new()?;
    let be = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &vk,
    };
    let cfg = EngineConfig {
        sample_rate: p.sample_rate,
        window_ms: p.rt_window_ms,
        hop_ms: p.rt_hop_ms,
        right_ctx_ms: p.rt_right_ctx_ms,
        front_pad_ms: p.rt_front_pad_ms,
        block_ms: p.rt_block_ms,
        min_hop_ms: 0,
        max_hop_ms: 0,
        backlog_limit_ms: p.rt_backlog_limit_ms,
        vad: false,
        vad_low: p.rt_vad_threshold_low,
        vad_high: p.rt_vad_threshold_high,
    };
    let mut session = Session::new(p)?;
    let mut out = Vec::new();
    let hops;
    {
        let mut engine = StreamEngine::new(cfg, |w: &[f32]| pipe.window_hop(w, &be, &mut session));
        for chunk in input.chunks(cfg.block_samples()) {
            out.extend_from_slice(&engine.push_block(chunk, Instant::now())?);
        }
        hops = engine.stats().hops as usize;
    }
    let rows = session.front.rows;
    let builds = session.front_builds;
    Ok((out, rows, builds, hops))
}

#[test]
#[ignore = "requires models and real-test.wav"]
fn incremental_front_reuses_rows_and_matches_full_window() -> Result<()> {
    if require(&model_dir().join("linxi.onnx")).is_none() || require(&audio_path()).is_none() {
        eprintln!("skip: models or audio missing");
        return Ok(());
    }
    let cfg_path = config_path();
    let mut p = Params::from_file(&cfg_path)?;
    let (sr_in, samples) = wav::read_wav(&audio_path())?;
    let sr = p.sample_rate;
    let input = resample::resample(&samples, sr_in, sr)?;
    let take = (sr as usize * 2).min(input.len());
    let input = &input[..take];

    p.rt_front_ctx_ms = 0;
    p.rt_front_pad_ms = 0;
    let (full, _, _, _) = run(&p, input)?;
    p.rt_front_ctx_ms = 100;
    let (inc, rows, builds, hops) = run(&p, input)?;
    eprintln!(
        "front reuse: rows={rows} builds={builds} hops={hops} out_lens {}/{}",
        full.len(),
        inc.len()
    );
    assert!(rows > 0, "front rows must be cached");
    assert_eq!(builds, hops as u64, "one front build per hop");
    let n = full.len().min(inc.len());
    let frame = sr as usize / 50;
    let r = pearson_r(&envelope(&full[..n], frame), &envelope(&inc[..n], frame));
    eprintln!("front reuse vs full-window envelope r={r:.4}");
    assert!(r >= 0.80, "incremental front envelope r {r:.4} < 0.80");
    Ok(())
}
