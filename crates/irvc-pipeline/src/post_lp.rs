//! Second-order Butterworth lowpass biquad shared by the offline post chain
//! and its streaming equivalent.
//!
//! Coefficients follow the RBJ cookbook (`Q = 1/√2`, 12 dB/oct) and are
//! recomputed from `cutoff_hz` and the sample rate on construction; the state
//! is Direct Form II transposed, so a whole-buffer pass and a chunked pass
//! with the same state produce the same samples.

/// Lowpass parameters (`post_lowpass` / `post_lowpass_hz`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lowpass {
    pub cutoff_hz: f32,
}

impl Default for Lowpass {
    fn default() -> Self {
        Self { cutoff_hz: 8000.0 }
    }
}

/// Streaming lowpass state: coefficients plus two state variables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LpState {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl LpState {
    /// Build filter state for `p.cutoff_hz` at `sr` (caller guarantees
    /// `0 < cutoff_hz < sr / 2`; config validation enforces it).
    pub fn new(p: &Lowpass, sr: u32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * p.cutoff_hz / sr as f32;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 - cos) / 2.0 / a0,
            b1: (1.0 - cos) / a0,
            b2: (1.0 - cos) / 2.0 / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Process a chunk in place, carrying the filter state across calls.
    pub fn process(&mut self, x: &mut [f32]) {
        for s in x.iter_mut() {
            let y = self.b0 * *s + self.z1;
            self.z1 = self.b1 * *s - self.a1 * y + self.z2;
            self.z2 = self.b2 * *s - self.a2 * y;
            *s = y;
        }
    }
}

/// Apply the lowpass to a whole buffer.
pub fn lowpass(x: &mut [f32], sr: u32, p: &Lowpass) {
    let mut st = LpState::new(p, sr);
    st.process(x);
}
