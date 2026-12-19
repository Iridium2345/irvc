//! Session-scoped state of the realtime engine: continuous RNG, smoothed peak
//! gain, dynamic hop control and the streaming post-effect chain.

use irvc_core::{Error, Result};

use crate::config::Params;
use crate::denoise::DenoiseState;
use crate::numpy_rng::NumpyRng;
use crate::realtime::stream_fx::StreamFx;

/// Rolling front-end rows of the current window (ContentVec features and raw
/// RMVPE F0), kept in [`Session`] so the next hop's overlap region reuses
/// them instead of recomputing the whole window front.
#[derive(Default)]
pub struct FrontRows {
    pub rows: usize,
    pub feats: Vec<f32>,
    pub pitchf: Vec<f32>,
}

/// Cross-window formant smoothing state (see [`crate::formant::EmaState`]).
pub type FormantState = crate::formant::EmaState;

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
    /// Session-level `proposed_pitch` semitone offset.
    pub proposed: ProposedPitch,
    /// Session-carried noise floor for `clean_audio`.
    pub denoise: DenoiseState,
    /// Cross-window formant smoothing state.
    pub formant: FormantState,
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
            proposed: ProposedPitch::default(),
            denoise: DenoiseState::default(),
            formant: FormantState::default(),
        })
    }

    /// Draw the next hop's `192 * t_len` standard-normal noise values.
    pub fn draw_rnd(&mut self, t_len: usize) -> Result<Vec<f32>> {
        Ok(self.rng.randn_f32(192 * t_len))
    }
}

/// Session-level `proposed_pitch` semitone offset: the raw F0 rows of every hop
/// accumulate in a bounded buffer and the offset is taken from the median of
/// the interpolated curve of the whole buffer (the offline whole-file
/// estimator), with a hysteresis margin so it does not flip between hops.
#[derive(Default)]
pub struct ProposedPitch {
    rows: Vec<f32>,
    up_key: i32,
    set: bool,
}

/// Upper bound of accumulated F0 rows; past it the older half is dropped.
const MAX_F0_ROWS: usize = 4096;
/// Extra distance beyond half a semitone required before the offset moves.
const KEY_HYSTERESIS: f32 = 0.25;

impl ProposedPitch {
    /// Add this hop's raw F0 rows (`0` = unvoiced) and return the semitone
    /// offset to apply.
    pub fn observe(&mut self, pitchf: &[f32], threshold: f32) -> i32 {
        self.rows.extend_from_slice(pitchf);
        if self.rows.len() > MAX_F0_ROWS {
            let drop = self.rows.len() - MAX_F0_ROWS / 2;
            self.rows.drain(..drop);
        }
        let mut v = crate::f0::filled_f0(&self.rows);
        if v.len() < 2 {
            return self.up_key;
        }
        v.sort_by(f32::total_cmp);
        let n = v.len();
        let median = if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        };
        if median <= 0.0 || median.is_nan() {
            return self.up_key;
        }
        let cont = 12.0 * (threshold as f64 / median as f64).log2();
        let candidate = cont.round_ties_even().clamp(-12.0, 12.0) as i32;
        if !self.set {
            self.up_key = candidate;
            self.set = true;
        } else if candidate != self.up_key
            && (cont - self.up_key as f64).abs() >= 0.5 + KEY_HYSTERESIS as f64
        {
            self.up_key = candidate;
        }
        self.up_key
    }

    /// Current semitone offset.
    pub fn up_key(&self) -> i32 {
        self.up_key
    }

    /// Whether any F0 row has been observed yet.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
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
