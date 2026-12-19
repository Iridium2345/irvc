//! End-to-end realtime TCP stream tests and the stress gate (needs models+GPU).
//!
//! Environment overrides: `IRVC_RT_STRESS_MS` sets the stress duration
//! (default 120000 for the short regression, 3600000 for the 1 h gate),
//! `IRVC_RT_WINDOW_MS` / `IRVC_RT_HOP_MS` select the window geometry.

use std::net::TcpListener;
use std::time::Instant;

use irvc_core::Result;
use irvc_cpu::CpuBackend;
use irvc_pipeline::config::Params;
use irvc_pipeline::pipeline::{OfflinePipeline, StageBackends};
use irvc_pipeline::realtime::engine::{EngineConfig, StreamEngine};
use irvc_pipeline::realtime::mock::{MockOpts, run_client};
use irvc_pipeline::realtime::net::{ServeOpts, ServeStats, serve};
use irvc_pipeline::realtime::state::Session;
use irvc_pipeline::realtime::stream_fx::StreamFx;
use irvc_pipeline::{config_path, fixtures_for, model_dir, require, share_dir};
use irvc_vulkan::VulkanBackend;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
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

/// Bind a listener and serve one connection with the mock client for `duration_ms`.
fn serve_once(
    listener: &TcpListener,
    engine: &mut StreamEngine<impl FnMut(&[f32]) -> Result<Vec<f32>>>,
    fx: &mut StreamFx,
    cfg: &EngineConfig,
    duration_ms: u64,
) -> Result<ServeStats> {
    let addr = listener
        .local_addr()
        .map_err(|e| irvc_core::Error::io(format!("addr: {e}")))?
        .to_string();
    let opts = MockOpts {
        addr,
        duration_ms,
        sample_rate: cfg.sample_rate,
        block_ms: cfg.block_ms,
        stream_id: 1,
    };
    let h = std::thread::spawn(move || run_client(&opts));
    let st = serve(
        listener,
        engine,
        cfg,
        &ServeOpts {
            duration_ms: Some(duration_ms.saturating_add(30_000)),
        },
        &mut |chunk| fx.process(chunk),
    )?;
    let m = h
        .join()
        .map_err(|_| irvc_core::Error::inference("mock client panicked"))??;
    println!(
        "stream window={} hop={} duration={}ms frames_out={} frames_in={} recv={} p95_latency_ms={:.1} max_backlog_ms={:.1}",
        cfg.window_ms,
        cfg.hop_ms,
        duration_ms,
        st.frames_out,
        st.frames_in,
        m.frames_recv,
        st.p95_latency_ms,
        st.max_backlog_ms
    );
    Ok(st)
}

/// Run one served connection with the mock client for `duration_ms`.
fn run_stream(p: &Params, duration_ms: u64) -> Result<ServeStats> {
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
    let cfg = engine_cfg(p);
    let mut warm_session = Session::new(p)?;
    let warm = vec![0.0f32; cfg.span_samples()];
    let _ = pipe.window_hop(&warm, &backends, &mut warm_session)?;
    let mut session = Session::new(p)?;
    let mut fx = StreamFx::new(&p.post, p.sample_rate);
    let mut engine =
        StreamEngine::new(cfg, |w: &[f32]| pipe.window_hop(w, &backends, &mut session));
    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(|e| irvc_core::Error::io(format!("bind: {e}")))?;
    serve_once(&listener, &mut engine, &mut fx, &cfg, duration_ms)
}

fn params_with_window() -> Params {
    let cfg = config_path();
    let mut p = Params::from_file(&cfg).expect("config");
    let w = env_u64("IRVC_RT_WINDOW_MS", 0) as u32;
    let h = env_u64("IRVC_RT_HOP_MS", 0) as u32;
    if w > 0 {
        p.rt_window_ms = w;
    }
    if h > 0 {
        p.rt_hop_ms = h;
    }
    if let Ok(v) = std::env::var("IRVC_RT_RIGHT_CTX_MS") {
        p.rt_right_ctx_ms = v.parse().expect("IRVC_RT_RIGHT_CTX_MS");
    }
    if let Ok(v) = std::env::var("IRVC_RT_FRONT_PAD_MS") {
        p.rt_front_pad_ms = v.parse().expect("IRVC_RT_FRONT_PAD_MS");
    }
    p.validate_config().expect("valid realtime config");
    p
}

fn models_missing() -> bool {
    if require(&model_dir().join("linxi.onnx")).is_none() {
        eprintln!("skip: models missing");
        return true;
    }
    false
}

#[test]
#[ignore]
fn realtime_tcp_roundtrip() -> Result<()> {
    if models_missing() {
        return Ok(());
    }
    let p = params_with_window();
    let st = run_stream(&p, 3000)?;
    let budget = engine_cfg(&p).latency_budget_ms();
    assert!(st.frames_out > 0, "no output frames");
    assert!(
        st.p95_latency_ms <= budget,
        "p95 latency {:.1} ms exceeds {:.1} ms budget (90% of window)",
        st.p95_latency_ms,
        budget
    );
    assert!(
        st.max_backlog_ms <= p.rt_backlog_limit_ms as f64,
        "backlog {:.1} ms exceeds limit",
        st.max_backlog_ms
    );
    Ok(())
}

#[test]
#[ignore]
fn realtime_stress_gate() -> Result<()> {
    if models_missing() {
        return Ok(());
    }
    let p = params_with_window();
    let duration = env_u64("IRVC_RT_STRESS_MS", 120_000);
    let t = Instant::now();
    let st = run_stream(&p, duration)?;
    let budget = engine_cfg(&p).latency_budget_ms();
    println!(
        "stress done in {:.1} s: frames_out={} p95_latency_ms={:.1} max_backlog_ms={:.1}",
        t.elapsed().as_secs_f64(),
        st.frames_out,
        st.p95_latency_ms,
        st.max_backlog_ms
    );
    assert!(
        st.frames_out > 0,
        "stress produced no output after {} ms",
        duration
    );
    assert!(
        st.p95_latency_ms <= budget,
        "p95 latency {:.1} ms exceeds {:.1} ms gate (90% of window)",
        st.p95_latency_ms,
        budget
    );
    assert!(
        st.max_backlog_ms <= p.rt_backlog_limit_ms as f64,
        "max backlog {:.1} ms exceeds {:.1} ms gate",
        st.max_backlog_ms,
        p.rt_backlog_limit_ms
    );
    Ok(())
}

#[test]
#[ignore]
fn realtime_stress_one_hour() -> Result<()> {
    if models_missing() {
        return Ok(());
    }
    let p = params_with_window();
    let st = run_stream(&p, 3_600_000)?;
    let budget = engine_cfg(&p).latency_budget_ms();
    assert!(st.frames_out > 0);
    assert!(
        st.p95_latency_ms <= budget,
        "p95 {:.1} exceeds {:.1} ms gate (90% of window)",
        st.p95_latency_ms,
        budget
    );
    assert!(
        st.max_backlog_ms <= p.rt_backlog_limit_ms as f64,
        "backlog {:.1}",
        st.max_backlog_ms
    );
    Ok(())
}
