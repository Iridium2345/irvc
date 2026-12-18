//! Voice-activity state machine with hysteresis thresholds.
//!
//! A block is voiced when its RMS energy reaches `high` and its zero-crossing
//! rate is speech-like; it becomes unvoiced when energy falls to `low` or the
//! zero-crossing rate indicates noise. States between the thresholds hold.

/// Zero-crossing rate above which a block is never considered speech.
const MAX_ZCR: f32 = 0.5;

/// Stateful VAD over input blocks.
pub struct Vad {
    low: f32,
    high: f32,
    voiced: bool,
}

impl Vad {
    /// New detector with low/high RMS thresholds in signal units.
    pub fn new(low: f32, high: f32) -> Self {
        Self {
            low,
            high,
            voiced: false,
        }
    }

    /// Current voiced state.
    pub fn voiced(&self) -> bool {
        self.voiced
    }

    /// Update with one input block; returns the new voiced state.
    pub fn update(&mut self, block: &[f32]) -> bool {
        if block.is_empty() {
            return self.voiced;
        }
        let rms = rms(block);
        let zcr = zero_crossing_rate(block);
        if zcr > MAX_ZCR || rms <= self.low {
            self.voiced = false;
        } else if rms >= self.high {
            self.voiced = true;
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
