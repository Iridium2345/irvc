//! Sliding-window streaming engine: overlap-save, crossfade, VAD skip, hop
//! control, latency and backlog statistics.

use std::time::Instant;

use irvc_core::Result;

use super::gate::GateHist;
use super::ring::SampleRing;
use super::state::HopCtrl;
use super::stats::Stats;
use super::vad::Vad;
use super::xfade::{blend_crossfade, crossfade_len};

/// Engine geometry and gate settings (all lengths in ms / samples).
#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    pub sample_rate: u32,
    pub window_ms: u32,
    pub hop_ms: u32,
    pub right_ctx_ms: u32,
    pub front_pad_ms: u32,
    pub block_ms: u32,
    pub min_hop_ms: u32,
    pub max_hop_ms: u32,
    pub backlog_limit_ms: f32,
    pub vad: bool,
    pub vad_low: f32,
    pub vad_high: f32,
}

impl EngineConfig {
    /// Window length in samples at `sample_rate`.
    pub fn window_samples(&self) -> usize {
        ms_to_samples(self.window_ms, self.sample_rate)
    }

    /// Nominal hop length in samples.
    pub fn hop_samples(&self) -> usize {
        ms_to_samples(self.hop_ms, self.sample_rate)
    }

    /// Block length in samples.
    pub fn block_samples(&self) -> usize {
        ms_to_samples(self.block_ms, self.sample_rate)
    }

    /// Chunk right-context length in samples.
    pub fn right_ctx_samples(&self) -> usize {
        ms_len(self.right_ctx_ms, self.sample_rate)
    }

    /// Extra front context on each side of the window, in samples.
    pub fn front_pad_samples(&self) -> usize {
        ms_len(self.front_pad_ms, self.sample_rate)
    }

    /// Analysis span length: window plus `front_pad_ms` on each side.
    pub fn span_samples(&self) -> usize {
        self.window_samples() + 2 * self.front_pad_samples()
    }

    /// Latency P95 gate: 90% of the window length.
    pub fn latency_budget_ms(&self) -> f64 {
        self.window_ms as f64 * 0.9
    }
}

fn ms_len(ms: u32, sr: u32) -> usize {
    (ms as u64 * sr as u64 / 1000) as usize
}

fn ms_to_samples(ms: u32, sr: u32) -> usize {
    ((ms as u64 * sr as u64) / 1000).max(1) as usize
}

/// Sliding-window streaming engine over an injected window function.
///
/// `window_fn` receives the analysis span (`front_pad_ms` of history, the
/// `window_samples` window, and `front_pad_ms` of lookahead) and returns the
/// window-length output; the engine emits only `ctx..ctx+hop` (overlap-save,
/// `ctx = window - hop - right_ctx`), crossfades its first `F` samples with the
/// previous window's tail, and advances the ring by the hop.
pub struct StreamEngine<F: FnMut(&[f32]) -> Result<Vec<f32>>> {
    cfg: EngineConfig,
    ring: SampleRing,
    history: Vec<f32>,
    window_fn: F,
    vad: Option<Vad>,
    gate: GateHist,
    prev_tail: Vec<f32>,
    hop: HopCtrl,
    stats: Stats,
}

impl<F: FnMut(&[f32]) -> Result<Vec<f32>>> StreamEngine<F> {
    /// New engine over `cfg` with the given window inference function.
    pub fn new(cfg: EngineConfig, window_fn: F) -> Self {
        let vad = cfg
            .vad
            .then(|| Vad::new(cfg.vad_low, cfg.vad_high, cfg.block_ms));
        Self {
            cfg,
            ring: SampleRing::new(),
            history: Vec::new(),
            window_fn,
            vad,
            gate: GateHist::new(),
            prev_tail: Vec::new(),
            hop: HopCtrl::new(cfg.hop_ms, cfg.min_hop_ms, cfg.max_hop_ms),
            stats: Stats::default(),
        }
    }

    /// Statistics accumulated so far.
    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Push one input block; returns the emitted output samples (0 or more
    /// hops' worth). Panics when the pending backlog exceeds the gate.
    pub fn push_block(&mut self, block: &[f32], arrival: Instant) -> Result<Vec<f32>> {
        let start_abs = self.ring.base() + self.ring.len() as u64;
        self.ring.push(block, arrival);
        if let Some(v) = self.vad.as_mut() {
            let voiced = v.update(block);
            let end_abs = self.ring.base() + self.ring.len() as u64;
            self.gate.record(start_abs, end_abs, voiced);
        }
        let w = self.cfg.window_samples();
        let need = w + self.cfg.front_pad_samples();
        let backlog_ms =
            self.ring.len().saturating_sub(need) as f64 * 1000.0 / self.cfg.sample_rate as f64;
        if backlog_ms > self.stats.max_backlog_ms {
            self.stats.max_backlog_ms = backlog_ms;
        }
        if backlog_ms > self.cfg.backlog_limit_ms as f64 {
            panic!(
                "realtime backlog {backlog_ms:.1} ms exceeds limit {:.1} ms",
                self.cfg.backlog_limit_ms
            );
        }
        let mut out = Vec::new();
        while self.ring.len() >= need {
            let chunk = self.process_hop(w)?;
            out.extend_from_slice(&chunk);
            self.stats.hops += 1;
        }
        Ok(out)
    }

    fn hop_samples(&self) -> usize {
        let h = ms_to_samples(self.hop.hop_ms(), self.cfg.sample_rate);
        h.min(self.cfg.window_samples()).max(1)
    }

    /// Gate decision for the chunk `[start, end)`: voiced when any input block
    /// overlapping the chunk was speech-like when it arrived (recorded
    /// per-block, not the latest state, because the ring holds lookahead).
    fn gate_voiced(&self, start: u64, end: u64) -> bool {
        self.vad.is_none() || self.gate.voiced(start, end)
    }

    /// Analysis span: front pad of history, the window, and front pad of
    /// lookahead from the ring. Missing history at stream start is zeros.
    fn window_span(&self, w: usize, pad: usize) -> Vec<f32> {
        if pad == 0 {
            return self.ring.window(w).to_vec();
        }
        let mut span = Vec::with_capacity(w + 2 * pad);
        let missing = pad.saturating_sub(self.history.len());
        span.resize(missing, 0.0);
        let start = self.history.len().saturating_sub(pad);
        span.extend_from_slice(&self.history[start..]);
        span.extend_from_slice(self.ring.window(w + pad));
        span
    }

    /// Keep the samples dropped by the hop as the next window's history.
    fn remember_history(&mut self, hop: usize) {
        let pad = self.cfg.front_pad_samples();
        if pad == 0 {
            return;
        }
        self.history.extend_from_slice(self.ring.window(hop));
        let excess = self.history.len().saturating_sub(pad);
        if excess > 0 {
            self.history.drain(..excess);
        }
    }

    fn process_hop(&mut self, w: usize) -> Result<Vec<f32>> {
        let hop = self.hop_samples();
        let right = self.cfg.right_ctx_samples();
        let ctx = w.checked_sub(hop + right).ok_or_else(|| {
            irvc_core::Error::params(format!(
                "hop {hop} + right context {right} exceeds window {w}"
            ))
        })?;
        let pad = self.cfg.front_pad_samples();
        let start = self.ring.base() + ctx as u64;
        let voiced = self.gate_voiced(start, start + hop as u64);
        let t0 = Instant::now();
        let y = if voiced {
            let span = self.window_span(w, pad);
            (self.window_fn)(&span)?
        } else {
            vec![0.0; w]
        };
        if y.len() != w {
            return Err(irvc_core::Error::shape(format!(
                "window function returned {} samples, expected {w}",
                y.len()
            )));
        }
        let mut chunk = y[ctx..ctx + hop].to_vec();
        let f = crossfade_len(w, hop, ctx);
        if f > 0 && self.prev_tail.len() == f {
            blend_crossfade(&mut chunk[..f], &self.prev_tail, f);
        }
        self.prev_tail = if f > 0 {
            y[ctx + hop..ctx + hop + f].to_vec()
        } else {
            Vec::new()
        };
        let abs = self.ring.base() + ctx as u64;
        if let Some(t_in) = self.ring.arrival_of(abs) {
            self.stats
                .latencies_ms
                .push(t_in.elapsed().as_secs_f64() * 1000.0);
        }
        self.remember_history(hop);
        self.ring.discard(hop);
        self.gate.trim(self.ring.base());
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.hop_wall_ms.push(wall_ms);
        self.hop.observe(wall_ms);
        Ok(chunk)
    }
}
