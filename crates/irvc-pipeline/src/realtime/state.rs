//! Session-scoped state of the realtime engine: continuous RNG, smoothed peak
//! gain, dynamic hop control and the streaming post-effect chain.

use irvc_core::{Error, Result};

use crate::config::Params;
use crate::numpy_rng::NumpyRng;
use crate::realtime::stream_fx::StreamFx;

/// Rolling front-end rows of the current window (ContentVec features and RMVPE
/// `pitch`/`pitchf`), kept in [`Session`] so the next hop's overlap region
/// reuses them instead of recomputing the whole window front.
#[derive(Default)]
pub struct FrontRows {
    pub rows: usize,
    pub feats: Vec<f32>,
    pub pitch: Vec<i64>,
    pub pitchf: Vec<f32>,
}

/// Per-session random noise stream: one generator instance seeded once, drawn
/// continuously across hops (never reseeded per hop).
pub struct Session {
    rng: NumpyRng,
    /// Streaming post-effect chain (`post_process`), applied to emitted chunks.
    pub fx: StreamFx,
    /// Smoothed peak-normalisation gain.
    pub gain: GainEma,
    /// Dynamic hop controller.
    pub hop: HopCtrl,
    /// Number of hops processed so far.
    pub hop_index: u64,
    /// Rolling front rows for the current window.
    pub front: FrontRows,
    /// Number of front computations (full-window or incremental span) run.
    pub front_builds: u64,
}

impl Session {
    pub fn new(params: &Params) -> Result<Self> {
        let seed = u32::try_from(params.rnd_seed)
            .map_err(|_| Error::params("rnd_seed exceeds NumPy u32 range"))?;
        Ok(Self {
            rng: NumpyRng::new(seed),
            fx: StreamFx::new(&params.post, params.sample_rate),
            gain: GainEma::default(),
            hop: HopCtrl::new(params.rt_hop_ms, params.rt_min_hop_ms, params.rt_max_hop_ms),
            hop_index: 0,
            front: FrontRows::default(),
            front_builds: 0,
        })
    }

    /// Draw the next hop's `192 * t_len` standard-normal noise values.
    pub fn draw_rnd(&mut self, t_len: usize) -> Result<Vec<f32>> {
        Ok(self.rng.randn_f32(192 * t_len))
    }
}

/// Peak-normalisation gain smoothed across hops: instant attack (lower gain as
/// soon as a louder window arrives), slow release.
pub struct GainEma {
    gain: f32,
}

impl Default for GainEma {
    fn default() -> Self {
        Self { gain: 1.0 }
    }
}

impl GainEma {
    /// Update the target from a window's peak and return the gain to apply.
    pub fn target(&mut self, peak: f32) -> f32 {
        let want = if peak > 0.99 { 0.99 / peak } else { 1.0 };
        if want < self.gain {
            self.gain = want;
        } else {
            self.gain += (want - self.gain) * 0.05;
        }
        self.gain
    }
}

/// Hop length controller: fixed `hop_ms` unless both `min_ms` and `max_ms` are
/// set and span a range; then the hop moves between them based on the measured
/// hop wall time (EMA) so the advance stays well under the budget.
pub struct HopCtrl {
    hop_ms: u32,
    min_ms: u32,
    max_ms: u32,
    ema_ms: f64,
}

impl HopCtrl {
    pub fn new(hop_ms: u32, min_ms: u32, max_ms: u32) -> Self {
        Self {
            hop_ms,
            min_ms,
            max_ms,
            ema_ms: 0.0,
        }
    }

    /// Current hop length in ms.
    pub fn hop_ms(&self) -> u32 {
        self.hop_ms
    }

    fn dynamic(&self) -> bool {
        self.min_ms > 0 && self.max_ms > self.min_ms
    }

    /// Record one hop's wall time and return the (possibly updated) hop.
    pub fn observe(&mut self, wall_ms: f64) -> u32 {
        if !self.dynamic() {
            return self.hop_ms;
        }
        self.ema_ms = if self.ema_ms == 0.0 {
            wall_ms
        } else {
            0.9 * self.ema_ms + 0.1 * wall_ms
        };
        let step = (self.hop_ms / 10).max(1);
        if self.ema_ms > 0.5 * self.hop_ms as f64 && self.hop_ms < self.max_ms {
            self.hop_ms = (self.hop_ms + step).min(self.max_ms);
        } else if self.ema_ms < 0.25 * self.hop_ms as f64 && self.hop_ms > self.min_ms {
            self.hop_ms = self.hop_ms.saturating_sub(step).max(self.min_ms);
        }
        self.hop_ms
    }
}
