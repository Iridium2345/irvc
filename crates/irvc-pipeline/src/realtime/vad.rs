//! Voice-activity detection relative to the input's own noise floor.
//!
//! Thresholds are multiples of a tracked noise floor: the minimum block RMS
//! over the last `FLOOR_SECONDS` of non-silent blocks (the current block is
//! not part of the floor it is compared against). A block is speech-like
//! when its RMS reaches `high` times the floor and its zero-crossing rate is
//! speech-like; it is silence when the RMS falls to `low` times the floor or
//! the zero-crossing rate is bad, so block-level hysteresis holds in between.
//! The gate state `voiced` opens when at least `VOTE_ON` of the blocks in the
//! last `VOTE_SECONDS` were speech-like and closes below `VOTE_OFF`, which
//! keeps short clicks from opening the gate. Measured input gain cancels out
//! (speech at 0.01×..1× of normal level gives the same decisions).

use std::collections::VecDeque;

/// Zero-crossing rate above which a block is never considered speech.
const MAX_ZCR: f32 = 0.5;
/// History used to track the noise floor.
const FLOOR_SECONDS: f32 = 10.0;
/// Window over which speech-like blocks are counted for the gate state.
const VOTE_SECONDS: f32 = 1.2;
/// Speech-like fraction that opens the gate.
const VOTE_ON: f32 = 0.25;
/// Speech-like fraction below which the gate closes.
const VOTE_OFF: f32 = 0.10;
/// Lower bound of the tracked noise floor; blocks at or below it are treated
/// as digital silence and stay silent.
const ABS_MIN_FLOOR: f32 = 1e-5;

/// Stateful VAD over input blocks.
pub struct Vad {
    low: f32,
    high: f32,
    floor_blocks: usize,
    vote_blocks: usize,
    rms_hist: VecDeque<f32>,
    flags: VecDeque<bool>,
    block_voiced: bool,
    voiced: bool,
}

impl Vad {
    /// New detector: `low`/`high` are multiples of the tracked noise floor for
    /// leaving/entering voiced on a block, `block_ms` the block length.
    pub fn new(low: f32, high: f32, block_ms: u32) -> Self {
        let block_ms = block_ms.max(1) as f32;
        let floor_blocks = ((FLOOR_SECONDS * 1000.0 / block_ms).round() as usize).max(1);
        let vote_blocks = ((VOTE_SECONDS * 1000.0 / block_ms).round() as usize).max(1);
        Self {
            low,
            high,
            floor_blocks,
            vote_blocks,
            rms_hist: VecDeque::with_capacity(floor_blocks),
            flags: VecDeque::with_capacity(vote_blocks),
            block_voiced: false,
            voiced: false,
        }
    }

    /// Current gate state.
    pub fn voiced(&self) -> bool {
        self.voiced
    }

    /// Tracked noise floor: minimum RMS over the floor window, or the
    /// absolute floor when no non-silent block has been seen yet.
    pub fn floor(&self) -> f32 {
        if self.rms_hist.is_empty() {
            return ABS_MIN_FLOOR;
        }
        self.rms_hist
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min)
            .max(ABS_MIN_FLOOR)
    }

    /// Update with one input block; returns the new gate state.
    pub fn update(&mut self, block: &[f32]) -> bool {
        if block.is_empty() {
            return self.voiced;
        }
        let rms = rms(block);
        let zcr = zero_crossing_rate(block);
        // The floor comes from the history only, so the current block cannot
        // raise the floor it is compared against (speech starting at stream
        // start still opens the gate).
        let floor = self.floor();
        let ratio = rms / floor;
        if zcr > MAX_ZCR || ratio <= self.low {
            self.block_voiced = false;
        } else if ratio >= self.high {
            self.block_voiced = true;
        }
        if rms > ABS_MIN_FLOOR {
            self.rms_hist.push_back(rms);
            while self.rms_hist.len() > self.floor_blocks {
                self.rms_hist.pop_front();
            }
        }
        self.flags.push_back(self.block_voiced);
        while self.flags.len() > self.vote_blocks {
            self.flags.pop_front();
        }
        let on = self.flags.iter().filter(|&&v| v).count();
        let frac = on as f32 / self.vote_blocks as f32;
        if frac >= VOTE_ON {
            self.voiced = true;
        } else if frac < VOTE_OFF {
            self.voiced = false;
        }
        self.voiced
    }
}

fn rms(block: &[f32]) -> f32 {
    let sum: f64 = block.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum / block.len() as f64).sqrt() as f32
}

fn zero_crossing_rate(block: &[f32]) -> f32 {
    if block.len() < 2 {
        return 0.0;
    }
    let mut crossings = 0usize;
    for w in block.windows(2) {
        if (w[0] >= 0.0) != (w[1] >= 0.0) {
            crossings += 1;
        }
    }
    crossings as f32 / (block.len() - 1) as f32
}
