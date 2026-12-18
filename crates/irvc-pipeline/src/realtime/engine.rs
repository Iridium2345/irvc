//! Sliding-window streaming engine: overlap-save, crossfade, VAD skip, hop
//! control, latency and backlog statistics.

use std::time::Instant;

use irvc_core::Result;

use super::ring::SampleRing;
use super::state::HopCtrl;
use super::vad::Vad;

/// Engine geometry and gate settings (all lengths in ms / samples).
#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    pub sample_rate: u32,
    pub window_ms: u32,
    pub hop_ms: u32,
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
}

fn ms_to_samples(ms: u32, sr: u32) -> usize {
    ((ms as u64 * sr as u64) / 1000).max(1) as usize
}

/// Latency/backlog statistics of a run.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub hops: u64,
    pub latencies_ms: Vec<f64>,
    pub max_backlog_ms: f64,
    pub hop_wall_ms: Vec<f64>,
}

impl Stats {
    /// 95th percentile of emitted-chunk latencies (ms).
    pub fn p95_latency_ms(&self) -> f64 {
        percentile(&self.latencies_ms, 0.95)
    }

    /// 95th percentile of hop wall times (ms).
    pub fn p95_hop_ms(&self) -> f64 {
        percentile(&self.hop_wall_ms, 0.95)
    }
}

fn percentile(xs: &[f64], p: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((v.len() as f64 * p).ceil() as usize).saturating_sub(1);
    v[idx.min(v.len() - 1)]
}

/// Sliding-window streaming engine over an injected window function.
///
/// `window_fn` receives one full window (`window_samples`) and returns the
/// window-length output; the engine emits only the middle hop segment
/// (overlap-save), crossfades its first `F` samples with the previous window's
/// tail, and advances the ring by the hop.
pub struct StreamEngine<F: FnMut(&[f32]) -> Result<Vec<f32>>> {
    cfg: EngineConfig,
    ring: SampleRing,
    window_fn: F,
    vad: Option<Vad>,
    prev_tail: Vec<f32>,
    hop: HopCtrl,
    stats: Stats,
}

impl<F: FnMut(&[f32]) -> Result<Vec<f32>>> StreamEngine<F> {
    /// New engine over `cfg` with the given window inference function.
    pub fn new(cfg: EngineConfig, window_fn: F) -> Self {
        let vad = cfg.vad.then(|| Vad::new(cfg.vad_low, cfg.vad_high));
        Self {
            cfg,
            ring: SampleRing::new(),
            window_fn,
            vad,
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
        self.ring.push(block, arrival);
        if let Some(v) = self.vad.as_mut() {
            v.update(block);
        }
        let w = self.cfg.window_samples();
        let backlog_ms =
            self.ring.len().saturating_sub(w) as f64 * 1000.0 / self.cfg.sample_rate as f64;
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
        while self.ring.len() >= w {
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

    fn process_hop(&mut self, w: usize) -> Result<Vec<f32>> {
        let hop = self.hop_samples();
        let ctx = (w - hop) / 2;
        let voiced = self.vad.as_ref().is_none_or(|v| v.voiced());
        let t0 = Instant::now();
        let y = if voiced {
            let win = self.ring.window(w).to_vec();
            (self.window_fn)(&win)?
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
        self.ring.discard(hop);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.hop_wall_ms.push(wall_ms);
        self.hop.observe(wall_ms);
        Ok(chunk)
    }
}

/// Crossfade span: previous window's tail and the current chunk's head, both
/// at most `hop` and `ctx` long.
fn crossfade_len(w: usize, hop: usize, ctx: usize) -> usize {
    let avail = w.saturating_sub(ctx + hop);
    ctx.min(hop).min(avail)
}

/// Blend `chunk[..f]` with the previous window's tail: weight `i / f` moves
/// from the previous value to the current one. Equal samples stay exact (no
/// rounding when the two windows already agree).
fn blend_crossfade(chunk: &mut [f32], prev: &[f32], f: usize) {
    for i in 0..f {
        if prev[i] != chunk[i] {
            let t = i as f32 / f as f32;
            chunk[i] = prev[i] * (1.0 - t) + chunk[i] * t;
        }
    }
}
