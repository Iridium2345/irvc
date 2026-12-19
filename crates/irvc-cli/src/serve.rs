//! `irvc-v2 serve`: realtime TCP framed-stream voice conversion server.

use std::net::TcpListener;
use std::path::PathBuf;

use irvc_core::{Error, Result};
use irvc_cpu::CpuBackend;
use irvc_pipeline::config::Params;
use irvc_pipeline::pipeline::{OfflinePipeline, StageBackends};
use irvc_pipeline::realtime::engine::{EngineConfig, StreamEngine};
use irvc_pipeline::realtime::mock::{MockOpts, run_client};
use irvc_pipeline::realtime::net::{ServeOpts, serve};
use irvc_pipeline::realtime::state::Session;
use irvc_pipeline::realtime::stream_fx::StreamFx;
use irvc_pipeline::{config_path, fixtures_for};

mod bind;

use bind::{Choice, env_dir, parse_u64};

#[derive(Default)]
struct ServeArgs {
    listen: Option<String>,
    backend: Option<String>,
    config: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    share_dir: Option<PathBuf>,
    duration_ms: Option<u64>,
    once: bool,
    mock_ms: Option<u64>,
}

fn parse_args(args: &[String]) -> Result<ServeArgs> {
    let mut out = ServeArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "--once" => out.once = true,
            "--listen" | "--backend" | "--config" | "--model-dir" | "--share-dir"
            | "--duration-ms" | "--mock-ms" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| Error::params(format!("missing value for `{key}`")))?;
                match key {
                    "--listen" => out.listen = Some(v.clone()),
                    "--backend" => out.backend = Some(v.clone()),
                    "--config" => out.config = Some(PathBuf::from(v)),
                    "--model-dir" => out.model_dir = Some(PathBuf::from(v)),
                    "--share-dir" => out.share_dir = Some(PathBuf::from(v)),
                    "--duration-ms" => out.duration_ms = Some(parse_u64(v, key)?),
                    _ => out.mock_ms = Some(parse_u64(v, key)?),
                }
            }
            other => return Err(Error::params(format!("unknown option `{other}`"))),
        }
        i += 1;
    }
    Ok(out)
}

fn engine_config(params: &Params) -> EngineConfig {
    EngineConfig {
        sample_rate: params.sample_rate,
        window_ms: params.rt_window_ms,
        hop_ms: params.rt_hop_ms,
        right_ctx_ms: params.rt_right_ctx_ms,
        front_pad_ms: params.rt_front_pad_ms,
        block_ms: params.rt_block_ms,
        min_hop_ms: params.rt_min_hop_ms,
        max_hop_ms: params.rt_max_hop_ms,
        backlog_limit_ms: params.rt_backlog_limit_ms,
        vad: params.rt_vad,
        vad_low: params.rt_vad_threshold_low,
        vad_high: params.rt_vad_threshold_high,
    }
}

fn load(args: &ServeArgs) -> Result<(Params, OfflinePipeline, EngineConfig, String, Choice)> {
    let cfg_path = args.config.clone().unwrap_or_else(config_path);
    let params = Params::from_file(&cfg_path)?;
    params.validate_config()?;
    let model_dir = args.model_dir.clone().unwrap_or_else(|| {
        if params.model_dir.is_empty() {
            env_dir("IRVC_V2_MODEL_DIR", "../output_model/onnx/linxi")
        } else {
            PathBuf::from(&params.model_dir)
        }
    });
    let share_dir = args
        .share_dir
        .clone()
        .unwrap_or_else(|| env_dir("IRVC_V2_SHARE_DIR", "../deploy/onnx-e2e"));
    let pipe = OfflinePipeline::load(
        &model_dir,
        &share_dir,
        &fixtures_for(&cfg_path),
        params.clone(),
    )?;
    let choice = match &args.backend {
        Some(s) => Choice::parse(s)?,
        None => Choice::Auto,
    };
    let cfg = engine_config(&params);
    let listen = args
        .listen
        .clone()
        .unwrap_or_else(|| params.rt_listen.clone());
    Ok((params, pipe, cfg, listen, choice))
}

/// Shared server context for one `serve` run.
struct ServeCtx<'a> {
    listener: &'a TcpListener,
    pipe: &'a OfflinePipeline,
    backends: &'a StageBackends<'a>,
    cfg: EngineConfig,
    params: &'a Params,
}

/// One built server stack for a single client connection: fresh session
/// state (RNG, formant EMA, denoise floor, gain, hop, post effects) so a
/// later client never inherits the previous one.
fn build_engine<'a>(
    pipe: &'a OfflinePipeline,
    backends: &'a StageBackends<'a>,
    cfg: EngineConfig,
    session: &'a mut Session,
) -> StreamEngine<impl FnMut(&[f32]) -> Result<Vec<f32>> + 'a> {
    StreamEngine::new(cfg, |w: &[f32]| pipe.window_hop(w, backends, session))
}

fn serve_mock(ctx: &ServeCtx<'_>, ms: u64) -> Result<i32> {
    let opts = MockOpts {
        addr: ctx
            .listener
            .local_addr()
            .map_err(|e| Error::io(format!("addr: {e}")))?
            .to_string(),
        duration_ms: ms,
        sample_rate: ctx.cfg.sample_rate,
        block_ms: ctx.cfg.block_ms,
        stream_id: 1,
    };
    let h = std::thread::spawn(move || run_client(&opts));
    let mut session = Session::new(ctx.params)?;
    let mut fx = StreamFx::new(&ctx.params.post, ctx.params.sample_rate);
    let mut engine = build_engine(ctx.pipe, ctx.backends, ctx.cfg, &mut session);
    let st = serve(
        ctx.listener,
        &mut engine,
        &ctx.cfg,
        &ServeOpts {
            duration_ms: Some(ms.saturating_add(10_000)),
        },
        &mut |chunk| fx.process(chunk),
    )?;
    let m = h
        .join()
        .map_err(|_| Error::inference("mock client thread panicked"))??;
    println!(
        "ok: frames={} p95_latency_ms={:.1} max_backlog_ms={:.1} recv_frames={} sent={}",
        st.frames_out, st.p95_latency_ms, st.max_backlog_ms, m.frames_recv, m.frames_sent
    );
    Ok(0)
}

fn serve_clients(ctx: &ServeCtx<'_>, args: &ServeArgs) -> Result<i32> {
    let addr = ctx
        .listener
        .local_addr()
        .map_err(|e| Error::io(format!("addr: {e}")))?;
    let mut total = 0u64;
    let (mut p95, mut backlog) = (0.0f64, 0.0f64);
    loop {
        println!("waiting for client on {addr}");
        let mut session = Session::new(ctx.params)?;
        let mut fx = StreamFx::new(&ctx.params.post, ctx.params.sample_rate);
        let mut engine = build_engine(ctx.pipe, ctx.backends, ctx.cfg, &mut session);
        let st = serve(
            ctx.listener,
            &mut engine,
            &ctx.cfg,
            &ServeOpts {
                duration_ms: args.duration_ms,
            },
            &mut |chunk| fx.process(chunk),
        )?;
        println!(
            "client disconnected: frames_in={} frames_out={} p95_latency_ms={:.1} max_backlog_ms={:.1}",
            st.frames_in, st.frames_out, st.p95_latency_ms, st.max_backlog_ms
        );
        total += st.frames_out;
        p95 = p95.max(st.p95_latency_ms);
        backlog = backlog.max(st.max_backlog_ms);
        if args.once || args.duration_ms.is_some() {
            break;
        }
    }
    println!("ok: frames={total} p95_latency_ms={p95:.1} max_backlog_ms={backlog:.1}");
    Ok(0)
}

/// Entry point for `irvc-v2 serve`.
pub(crate) fn run_serve(args: &[String]) -> Result<i32> {
    let a = parse_args(args)?;
    let (params, pipe, cfg, listen, choice) = load(&a)?;
    let cpu = CpuBackend;
    let vk = bind::open_vk(choice)?;
    let backends = bind::stage_backends(choice, &cpu, &vk);
    let mut warm_session = Session::new(&params)?;
    let warm = vec![0.0f32; cfg.span_samples()];
    let _ = pipe.window_hop(&warm, &backends, &mut warm_session)?;
    let listener =
        TcpListener::bind(&listen).map_err(|e| Error::io(format!("bind {listen}: {e}")))?;
    let local = listener
        .local_addr()
        .map_err(|e| Error::io(format!("addr: {e}")))?;
    println!("listening {local}");
    println!(
        "backend={} window_ms={} hop_ms={}",
        bind::name(choice),
        cfg.window_ms,
        cfg.hop_ms
    );
    let ctx = ServeCtx {
        listener: &listener,
        pipe: &pipe,
        backends: &backends,
        cfg,
        params: &params,
    };
    if let Some(ms) = a.mock_ms {
        return serve_mock(&ctx, ms);
    }
    serve_clients(&ctx, &a)
}
