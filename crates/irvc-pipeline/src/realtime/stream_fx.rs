//! Stateful streaming versions of the `post_process` effects.
//!
//! Each effect keeps its own state across `process` calls, so chunked
//! processing produces the same samples as running the whole-buffer
//! [`crate::post_fx::apply`] over the concatenated chunks. The order of
//! operations is identical: reverb, limiter, gain, compressor, delay, lowpass.
//!
//! Reference implementation (comb/allpass tunings and formulas) mirrors
//! `post_fx`.

use crate::post_fx::{Compressor, Delay, Limiter, PostFx, Reverb};
use crate::post_lp::LpState;

const COMB_TUNINGS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_TUNINGS: [usize; 4] = [556, 441, 341, 225];

/// Streaming reverb state (8 combs + 4 allpasses, mono Freeverb).
struct ReverbState {
    combs: Vec<Vec<f32>>,
    aps: Vec<Vec<f32>>,
    cidx: [usize; 8],
    aidx: [usize; 4],
    store: [f32; 8],
    feedback: f32,
    d1: f32,
    wet: f32,
    dry: f32,
}

impl ReverbState {
    fn new(p: &Reverb, sr: u32) -> Self {
        let scale = sr as f32 / 44100.0;
        let len = |t: usize| ((t as f32 * scale).round() as usize).max(1);
        let combs = COMB_TUNINGS.iter().map(|&t| vec![0.0; len(t)]).collect();
        let aps = ALLPASS_TUNINGS.iter().map(|&t| vec![0.0; len(t)]).collect();
        Self {
            combs,
            aps,
            cidx: [0; 8],
            aidx: [0; 4],
            store: [0.0; 8],
            feedback: 0.7 + 0.28 * p.room_size,
            d1: 0.4 * p.damping,
            wet: p.wet_level * 3.0,
            dry: p.dry_level * 2.0,
        }
    }

    fn process(&mut self, x: &mut [f32]) {
        for s in x.iter_mut() {
            let input = *s * 0.015;
            let mut acc = 0.0f32;
            for (c, buf) in self.combs.iter_mut().enumerate() {
                let out = buf[self.cidx[c]];
                self.store[c] = out * (1.0 - self.d1) + self.store[c] * self.d1;
                buf[self.cidx[c]] = input + self.store[c] * self.feedback;
                self.cidx[c] = (self.cidx[c] + 1) % buf.len();
                acc += out;
            }
            for (a, buf) in self.aps.iter_mut().enumerate() {
                let out = buf[self.aidx[a]];
                buf[self.aidx[a]] = acc + out * 0.5;
                self.aidx[a] = (self.aidx[a] + 1) % buf.len();
                acc = out - acc;
            }
            *s = *s * self.dry + acc * self.wet;
        }
    }
}

/// Streaming peak limiter state.
struct LimiterState {
    thr: f32,
    rel: f32,
    env: f32,
}

impl LimiterState {
    fn new(p: &Limiter, sr: u32) -> Self {
        Self {
            thr: 10f32.powf(p.threshold_db / 20.0),
            rel: time_coef(p.release_ms, sr),
            env: 0.0,
        }
    }

    fn process(&mut self, x: &mut [f32]) {
        for s in x.iter_mut() {
            self.env = (self.env * self.rel).max(s.abs());
            if self.env > self.thr {
                *s *= self.thr / self.env;
            }
        }
    }
}

/// Streaming feed-forward compressor state.
struct CompressorState {
    att: f32,
    rel: f32,
    slope: f32,
    threshold_db: f32,
    env: f32,
}

impl CompressorState {
    fn new(p: &Compressor, sr: u32) -> Self {
        Self {
            att: time_coef(p.attack_ms, sr),
            rel: time_coef(p.release_ms, sr),
            slope: 1.0 - 1.0 / p.ratio,
            threshold_db: p.threshold_db,
            env: 0.0,
        }
    }

    fn process(&mut self, x: &mut [f32]) {
        for s in x.iter_mut() {
            let level = s.abs();
            let coef = if level > self.env { self.att } else { self.rel };
            self.env = coef * self.env + (1.0 - coef) * level;
            if self.env > 0.0 {
                let over_db = 20.0 * self.env.log10() - self.threshold_db;
                if over_db > 0.0 {
                    *s *= 10f32.powf(-over_db * self.slope / 20.0);
                }
            }
        }
    }
}

/// Streaming feedback delay state.
struct DelayState {
    line: Vec<f32>,
    idx: usize,
    feedback: f32,
    mix: f32,
}

impl DelayState {
    fn new(p: &Delay, sr: u32) -> Self {
        let len = ((p.delay_seconds * sr as f32).round() as usize).max(1);
        Self {
            line: vec![0.0; len],
            idx: 0,
            feedback: p.feedback,
            mix: p.mix,
        }
    }

    fn process(&mut self, x: &mut [f32]) {
        for s in x.iter_mut() {
            let delayed = self.line[self.idx];
            self.line[self.idx] = *s + delayed * self.feedback;
            *s = *s * (1.0 - self.mix) + delayed * self.mix;
            self.idx = (self.idx + 1) % self.line.len();
        }
    }
}

fn time_coef(ms: f32, sr: u32) -> f32 {
    (-1000.0 / (ms.max(1e-9) * sr as f32)).exp()
}

/// Streaming post-processing chain; one state machine per enabled effect.
pub struct StreamFx {
    reverb: Option<ReverbState>,
    limiter: Option<LimiterState>,
    gain: Option<f32>,
    compressor: Option<CompressorState>,
    delay: Option<DelayState>,
    lowpass: Option<LpState>,
}

impl StreamFx {
    /// Build the chain in reference order from the configured effects.
    pub fn new(fx: &PostFx, sr: u32) -> Self {
        Self {
            reverb: fx.reverb.as_ref().map(|p| ReverbState::new(p, sr)),
            limiter: fx.limiter.as_ref().map(|p| LimiterState::new(p, sr)),
            gain: fx.gain_db.map(|db| 10f32.powf(db / 20.0)),
            compressor: fx.compressor.as_ref().map(|p| CompressorState::new(p, sr)),
            delay: fx.delay.as_ref().map(|p| DelayState::new(p, sr)),
            lowpass: fx.lowpass.as_ref().map(|p| LpState::new(p, sr)),
        }
    }

    /// Process one chunk in place, carrying every effect's state over.
    pub fn process(&mut self, x: &mut [f32]) {
        if let Some(r) = self.reverb.as_mut() {
            r.process(x);
        }
        if let Some(l) = self.limiter.as_mut() {
            l.process(x);
        }
        if let Some(f) = self.gain {
            for s in x.iter_mut() {
                *s *= f;
            }
        }
        if let Some(c) = self.compressor.as_mut() {
            c.process(x);
        }
        if let Some(d) = self.delay.as_mut() {
            d.process(x);
        }
        if let Some(l) = self.lowpass.as_mut() {
            l.process(x);
        }
    }
}
