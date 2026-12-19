//! Realtime-vs-offline quality gate: streaming output compared with the
//! offline whole-file conversion on the same audio (envelope and F0).
//! `IRVC_RT_WINDOW_MS` / `IRVC_RT_HOP_MS` override the window geometry;
//! `IRVC_RT_AUDIO` overrides the input WAV (default `real-test.wav`).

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

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

fn audio_path() -> PathBuf {
    match std::env::var("IRVC_RT_AUDIO") {
        Ok(v) => PathBuf::from(v),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../real-test.wav"),
    }
}

fn engine_cfg(p: &Params) -> EngineConfig {
    EngineConfig {
        sample_rate: p.sample_rate,
        window_ms: p.rt_window_ms,
        hop_ms: p.rt_hop_ms,
        right_ctx_ms: p.rt_right_ctx_ms,
        front_pad_ms: p.rt_front_pad_ms,
        block_ms: p.rt_block_ms,
        min_hop_ms: p.rt_min_hop_ms,
        max_hop_ms: p.rt_max_hop_ms,
        backlog_limit_ms: p.rt_backlog_limit_ms,
        vad: p.rt_vad,
        vad_low: p.rt_vad_threshold_low,
        vad_high: p.rt_vad_threshold_high,
    }
}

/// RMS envelope per `frame`-sample window.
fn envelope(x: &[f32], frame: usize) -> Vec<f32> {
    x.chunks(frame)
        .map(|c| {
            let s: f64 = c.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            (s / c.len() as f64).sqrt() as f32
        })
        .collect()
}

/// Autocorrelation F0 estimate of one frame (0 when unvoiced).
fn f0_autocorr(frame: &[f32], sr: f32) -> f32 {
    let n = frame.len();
    let rms = (frame.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
    if rms < 0.005 {
        return 0.0;
    }
    let min_lag = (sr / 1000.0) as usize;
    let max_lag = (sr / 70.0) as usize;
    let mut best = 0.0f32;
    let mut best_lag = 0usize;
    for lag in min_lag..max_lag.min(n - 1) {
        let mut acc = 0.0f32;
        let mut e0 = 0.0f32;
        let mut e1 = 0.0f32;
        for i in 0..n - lag {
            acc += frame[i] * frame[i + lag];
            e0 += frame[i] * frame[i];
            e1 += frame[i + lag] * frame[i + lag];
        }
        let denom = (e0 * e1).sqrt();
        if denom > 0.0 {
            let r = acc / denom;
            if r > best {
                best = r;
                best_lag = lag;
            }
        }
    }
    if best < 0.3 || best_lag == 0 {
        0.0
    } else {
        sr / best_lag as f32
    }
}

/// `(pearson_r, relative_median_error, voiced_frames)` of log F0 on frames
/// voiced in both signals.
fn f0_compare(a: &[f32], b: &[f32], sr: u32) -> (f64, f64, usize) {
    let frame = (sr as usize) / 25;
    let step = sr as usize / 50;
    let mut la = Vec::new();
    let mut lb = Vec::new();
    let mut errs = Vec::new();
    let n = a.len().min(b.len());
    let mut start = 0usize;
    while start + frame <= n {
        let fa = f0_autocorr(&a[start..start + frame], sr as f32);
        let fb = f0_autocorr(&b[start..start + frame], sr as f32);
        if fa > 0.0 && fb > 0.0 {
            la.push(fa.log2());
            lb.push(fb.log2());
            errs.push(((fa - fb).abs() / fa) as f64);
        }
        start += step;
    }
    let voiced = la.len();
    errs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let median_err = errs.get(errs.len() / 2).copied().unwrap_or(f64::INFINITY);
    (pearson_r(&la, &lb), median_err, voiced)
}

/// Run offline conversion and the streaming engine on the same audio.
/// Returns `(offline, streaming, offset_samples, stream_hop_wall_ms)`.
struct Compare {
    offline: Vec<f32>,
    streamed: Vec<f32>,
    ctx: usize,
    wall: Vec<f64>,
}

fn compare(p: &Params) -> Result<Compare> {
    let cfg_path = config_path();
    let pipe = OfflinePipeline::load(
        &model_dir(),
        &share_dir(),
        &fixtures_for(&cfg_path),
        p.clone(),
    )?;
    let cpu = CpuBackend;
    let vk = VulkanBackend::new()?;
    let backends = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &vk,
    };
    let path = audio_path();
    let (sr_in, samples) = wav::read_wav(&path)?;
    let sr = p.sample_rate;
    let input = if sr_in == sr {
        samples
    } else {
        resample::resample(&samples, sr_in, sr)?
    };
    let offline = pipe.convert(&backends, sr, &input)?;
    let cfg = engine_cfg(p);
    let mut session = Session::new(p)?;
    let mut engine =
        StreamEngine::new(cfg, |w: &[f32]| pipe.window_hop(w, &backends, &mut session));
    let block = cfg.block_samples();
    let mut streamed = Vec::with_capacity(input.len());
    for chunk in input.chunks(block) {
        let out = engine.push_block(chunk, Instant::now())?;
        streamed.extend_from_slice(&out);
    }
    let ctx = cfg.window_samples() - cfg.hop_samples() - cfg.right_ctx_samples();
    let wall: Vec<f64> = engine.stats().hop_wall_ms.clone();
    Ok(Compare {
        offline: offline.samples,
        streamed,
        ctx,
        wall,
    })
}

fn params() -> Params {
    let mut p = Params::from_file(&config_path()).expect("config");
    // Gate calibration profile (thresholds are calibrated here; see docs/spec.md).
    p.pitch = 0;
    p.index_rate = 0.75;
    p.protect = 0.33;
    p.filter_radius = 3;
    p.f0_repair = false;
    p.formant_smooth = 0.0;
    p.highpass = true;
    p.f0_autotune = false;
    p.proposed_pitch = false;
    p.clean_audio = false;
    if let Some(w) = env_u32("IRVC_RT_WINDOW_MS") {
        p.rt_window_ms = w;
    }
    if let Some(h) = env_u32("IRVC_RT_HOP_MS") {
        p.rt_hop_ms = h;
    }
    if let Some(r) = env_u32("IRVC_RT_RIGHT_CTX_MS") {
        p.rt_right_ctx_ms = r;
    }
    if let Some(pad) = env_u32("IRVC_RT_FRONT_PAD_MS") {
        p.rt_front_pad_ms = pad;
    }
    p.validate_config().expect("valid realtime config");
    p
}

fn models_missing() -> bool {
    for p in [model_dir().join("linxi.onnx"), audio_path()] {
        if require(&p).is_none() {
            eprintln!("skip: input missing: {}", p.display());
            return true;
        }
    }
    false
}

#[test]
#[ignore]
fn realtime_stream_quality_matches_offline() -> Result<()> {
    if models_missing() {
        return Ok(());
    }
    let p = params();
    let c = compare(&p)?;
    let (offline, streamed, ctx, wall) = (c.offline, c.streamed, c.ctx, c.wall);
    let n = streamed.len().min(offline.len().saturating_sub(ctx));
    assert!(
        n > p.sample_rate as usize,
        "stream produced too few samples: {n}"
    );
    let off = &offline[ctx..ctx + n];
    let on = &streamed[..n];
    let env_frame = p.sample_rate as usize / 50;
    let ea = envelope(off, env_frame);
    let eb = envelope(on, env_frame);
    let env_r = pearson_r(&ea, &eb);
    let (f0_r, f0_err, voiced) = f0_compare(off, on, p.sample_rate);
    let mut w = wall.clone();
    w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let hop_p95 = w[(w.len() * 95 / 100).min(w.len().saturating_sub(1))];
    let hop_med = w[w.len() / 2];
    println!(
        "quality window={} hop={} n={} env_r={env_r:.4} f0_r={f0_r:.4} f0_med_rel_err={f0_err:.4} voiced={voiced} hop_med={hop_med:.1}ms hop_p95={hop_p95:.1}ms",
        p.rt_window_ms, p.rt_hop_ms, n
    );
    assert!(!wall.is_empty(), "no hop walls recorded");
    // Quality gate (see docs/spec.md, realtime section).
    assert!(env_r >= 0.90, "envelope correlation {env_r:.4} < 0.90");
    assert!(f0_r >= 0.65, "F0 correlation {f0_r:.4} < 0.65");
    assert!(
        f0_err <= 0.02,
        "F0 median relative error {f0_err:.4} > 0.02"
    );
    assert!(voiced >= 100, "too few voiced frames: {voiced}");
    Ok(())
}
