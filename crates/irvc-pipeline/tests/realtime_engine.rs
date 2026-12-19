//! Overlap-save streaming engine tests with an injected window function.

use std::time::Instant;

use irvc_core::Result;
use irvc_pipeline::realtime::engine::{EngineConfig, StreamEngine};

fn cfg(sample_rate: u32, window_ms: u32, hop_ms: u32) -> EngineConfig {
    EngineConfig {
        sample_rate,
        window_ms,
        hop_ms,
        right_ctx_ms: (window_ms - hop_ms) / 2,
        front_pad_ms: 0,
        block_ms: 100,
        min_hop_ms: 0,
        max_hop_ms: 0,
        backlog_limit_ms: 3000.0,
        vad: false,
        vad_low: 2.0,
        vad_high: 4.0,
    }
}

#[test]
fn right_context_moves_chunk_toward_window_end() {
    let mut c = cfg(1000, 300, 100);
    c.right_ctx_ms = 50; // ctx = 300 - 100 - 50 = 150
    let mut eng = StreamEngine::new(c, identity);
    let input: Vec<f32> = (0..1000).map(|i| i as f32).collect();
    let mut out = Vec::new();
    for block in input.chunks(100) {
        out.extend(eng.push_block(block, Instant::now()).expect("push"));
    }
    assert_eq!(out.len(), 800);
    assert_eq!(out, input[150..950].to_vec());
}

#[test]
fn latency_budget_is_ninety_percent_of_window() {
    for (window_ms, budget) in [(300, 270.0), (400, 360.0), (500, 450.0), (1000, 900.0)] {
        let c = cfg(1000, window_ms, window_ms / 2);
        assert!((c.latency_budget_ms() - budget).abs() < 1e-9);
    }
}

#[test]
fn front_pad_adds_history_and_lookahead_to_the_span() {
    // 1000 Hz: window 300, hop 100, right ctx 100 => ctx 100, front pad 50.
    let mut c = cfg(1000, 300, 100);
    c.front_pad_ms = 50;
    let spans = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Vec<f32>>::new()));
    let s2 = spans.clone();
    let mut eng = StreamEngine::new(c, move |span: &[f32]| {
        s2.lock().unwrap().push(span.to_vec());
        Ok(span[50..350].to_vec())
    });
    let input: Vec<f32> = (0..1200).map(|i| i as f32).collect();
    let mut out = Vec::new();
    for block in input.chunks(100) {
        out.extend(eng.push_block(block, Instant::now()).expect("push"));
    }
    let got = spans.lock().unwrap();
    assert_eq!(
        got.len(),
        9,
        "1200 samples with 50 lookahead fill 9 hops of 100"
    );
    assert!(got.iter().all(|s| s.len() == 400), "span = 300 + 2*50");
    assert_eq!(
        got[0][..50],
        [0.0; 50],
        "zero history before the stream start"
    );
    assert_eq!(got[0][50..400], input[..350].to_vec());
    assert_eq!(
        got[1][..50],
        input[50..100].to_vec(),
        "history carries dropped samples"
    );
    assert_eq!(got[1][50..400], input[100..450].to_vec());
    assert_eq!(out[..100], input[100..200].to_vec());
    assert_eq!(out[100..200], input[200..300].to_vec());
}
fn identity(w: &[f32]) -> Result<Vec<f32>> {
    Ok(w.to_vec())
}

#[test]
fn overlap_save_emits_middle_of_window() {
    // 1000 Hz => 1 sample per ms; W=300, H=100, C=(W-H)/2=100.
    let mut eng = StreamEngine::new(cfg(1000, 300, 100), identity);
    let input: Vec<f32> = (0..1000).map(|i| i as f32).collect();
    let mut out = Vec::new();
    for block in input.chunks(100) {
        out.extend(eng.push_block(block, Instant::now()).expect("push"));
    }
    // After 10 blocks: 8 hops, consuming 800 samples, output = input[100..900].
    assert_eq!(out.len(), 800, "8 hops of 100 samples");
    assert_eq!(out, input[100..900].to_vec());
}

#[test]
fn crossfade_blends_previous_window_tail_into_next_chunk() {
    let mut n = 0u32;
    let mut eng = StreamEngine::new(cfg(1000, 300, 100), move |w: &[f32]| {
        n += 1;
        let scale = 1.0 + 9.0 * (n as f32 - 1.0); // window 1: 1x, window 2: 10x
        Ok(w.iter().map(|v| v * scale).collect())
    });
    let input: Vec<f32> = vec![1.0; 500];
    let mut out = Vec::new();
    for block in input.chunks(100) {
        out.extend(eng.push_block(block, Instant::now()).expect("push"));
    }
    // 500 samples => 3 hops (300, 400, 500), out len 300.
    assert_eq!(out.len(), 300);
    // First hop: window 1 (scale 1) => all ones.
    assert!(out[..100].iter().all(|v| (v - 1.0).abs() < 1e-6));
    // Second hop: window 2 (scale 10). Its first F=100 samples blend prev tail
    // (1.0) with current chunk (10.0): weight t = i/F.
    for i in 0..100 {
        let t = i as f32 / 100.0;
        let want = 1.0 * (1.0 - t) + 10.0 * t;
        assert!(
            (out[100 + i] - want).abs() < 1e-4,
            "blend sample {i}: got {} want {want}",
            out[100 + i]
        );
    }
}

#[test]
fn backlog_over_limit_panics() {
    let mut cfg = cfg(1000, 300, 100);
    cfg.backlog_limit_ms = 500.0;
    let mut eng = StreamEngine::new(cfg, identity);
    // 1000 samples at 1000 Hz: backlog = (1000 - 300) ms = 700 ms > 500.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = eng.push_block(&vec![0.0; 1000], Instant::now());
    }));
    let err = res.expect_err("backlog over limit must panic");
    let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(
        msg.contains("backlog"),
        "panic message names backlog: {msg}"
    );
}

#[test]
fn latency_is_measured_from_input_arrival() {
    let mut eng = StreamEngine::new(cfg(1000, 300, 100), identity);
    let arrival = Instant::now() - std::time::Duration::from_millis(150);
    let mut out = Vec::new();
    for _ in 0..4 {
        out.extend(eng.push_block(&vec![0.1; 100], arrival).expect("push"));
    }
    assert!(!out.is_empty());
    let p95 = eng.stats().p95_latency_ms();
    assert!(
        (149.0..500.0).contains(&p95),
        "latency should reflect ~150 ms arrival age, got {p95}"
    );
}

#[test]
fn vad_silence_skips_window_function_and_emits_zeros() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let c2 = calls.clone();
    let mut cfg = cfg(1000, 300, 100);
    cfg.vad = true;
    let mut eng = StreamEngine::new(cfg, move |w: &[f32]| {
        c2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(w.to_vec())
    });
    // Silent blocks: VAD stays silent, no window call, output zeros.
    let mut out = Vec::new();
    for _ in 0..4 {
        out.extend(
            eng.push_block(&vec![0.0; 100], Instant::now())
                .expect("push"),
        );
    }
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert!(out.iter().all(|v| *v == 0.0));
    assert_eq!(out.len(), 200, "4 blocks => 2 hops of zeros");
    // Speech-like blocks (modulated tone): the noise-floor gate opens and the
    // window function is called.
    let tone = |amp: f32| -> Vec<f32> {
        (0..100)
            .map(|i| amp * (2.0 * std::f32::consts::PI * 100.0 * i as f32 / 1000.0).sin())
            .collect()
    };
    for _ in 0..6 {
        for amp in [0.5f32, 0.5, 0.02, 0.5] {
            let _ = eng.push_block(&tone(amp), Instant::now()).expect("push");
        }
    }
    assert!(calls.load(std::sync::atomic::Ordering::Relaxed) > 0);
}

#[test]
fn vad_gate_does_not_drop_speech_before_a_pause() {
    // 48 kHz, 2 s window, 1.2 s hop, 200 ms right context, 700 ms front pad:
    // the ring holds 900 ms of lookahead beyond the emitted chunk, so gating
    // on the latest block would zero a hop that still contains speech.
    let sr = 48000u32;
    let c = EngineConfig {
        sample_rate: sr,
        window_ms: 2000,
        hop_ms: 1200,
        right_ctx_ms: 200,
        front_pad_ms: 700,
        block_ms: 50,
        min_hop_ms: 0,
        max_hop_ms: 0,
        backlog_limit_ms: 30_000.0,
        vad: true,
        vad_low: 2.0,
        vad_high: 4.0,
    };
    let pad = c.front_pad_samples();
    let w = c.window_samples();
    let mut eng = StreamEngine::new(c, move |span: &[f32]| -> Result<Vec<f32>> {
        Ok(span[pad..pad + w].to_vec())
    });
    let n = sr as usize;
    let mut input: Vec<f32> = (0..n)
        .map(|i| 0.0003 * ((i as f32 * 12.9898).sin() * 43758.547).fract())
        .collect();
    input.extend((0..n * 2).map(|i| {
        let t = i as f32 / sr as f32;
        let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
        0.05 * env * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
    }));
    input.extend((0..n * 2).map(|i| 0.0003 * ((i as f32 * 12.9898).sin() * 43758.547).fract()));
    let block = c.block_samples();
    let mut out = Vec::new();
    for b in input.chunks(block) {
        out.extend(eng.push_block(b, Instant::now()).expect("push"));
    }
    let ctx = w - c.hop_samples() - c.right_ctx_samples();
    let len = out.len().min(input.len() - ctx);
    let dropped = (0..len)
        .filter(|&i| input[ctx + i].abs() > 0.005 && out[i].abs() < 1e-6)
        .count();
    assert_eq!(dropped, 0, "VAD gate dropped speech samples");
}
