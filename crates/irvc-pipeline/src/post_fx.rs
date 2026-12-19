//! Post-processing chain (`post_process`): reverb, limiter, gain, compressor,
//! delay, lowpass in reference order; `Some` selects an effect in [`PostFx`].
pub use crate::post_lp::Lowpass;
const COMB_TUNINGS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_TUNINGS: [usize; 4] = [556, 441, 341, 225];
macro_rules! defaults {
    ($ty:ident: $($f:ident = $v:expr),+) => {
        impl Default for $ty {
            fn default() -> Self {
                Self { $($f: $v),+ }
            }
        }
    };
}
/// Freeverb reverb parameters (`width` shapes stereo output only).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reverb {
    pub room_size: f32,
    pub damping: f32,
    pub wet_level: f32,
    pub dry_level: f32,
    pub width: f32,
}
defaults!(Reverb: room_size = 0.5, damping = 0.5, wet_level = 0.33, dry_level = 0.4, width = 1.0);
/// Peak limiter parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limiter {
    pub threshold_db: f32,
    pub release_ms: f32,
}
defaults!(Limiter: threshold_db = -6.0, release_ms = 0.05);
/// Feed-forward compressor parameters (`ratio` 1.0 is bitwise identity).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Compressor {
    pub threshold_db: f32,
    pub ratio: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
}
defaults!(Compressor: threshold_db = 0.0, ratio = 1.0, attack_ms = 1.0, release_ms = 100.0);
/// Feedback delay parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Delay {
    pub delay_seconds: f32,
    pub feedback: f32,
    pub mix: f32,
}
defaults!(Delay: delay_seconds = 0.5, feedback = 0.0, mix = 0.5);
/// `post_process` settings; `None` keeps an effect off.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PostFx {
    pub reverb: Option<Reverb>,
    pub limiter: Option<Limiter>,
    pub gain_db: Option<f32>,
    pub compressor: Option<Compressor>,
    pub delay: Option<Delay>,
    pub lowpass: Option<Lowpass>,
}
/// Apply the enabled effects in reference order.
pub fn apply(x: &mut [f32], sr: u32, fx: &PostFx) {
    if let Some(p) = &fx.reverb {
        reverb(x, sr, p);
    }
    if let Some(p) = &fx.limiter {
        limiter(x, sr, p);
    }
    if let Some(db) = fx.gain_db {
        gain(x, db);
    }
    if let Some(p) = &fx.compressor {
        compressor(x, sr, p);
    }
    if let Some(p) = &fx.delay {
        delay(x, sr, p);
    }
    if let Some(p) = &fx.lowpass {
        crate::post_lp::lowpass(x, sr, p);
    }
}
/// Scale every sample by `gain_db` decibels.
pub fn gain(x: &mut [f32], gain_db: f32) {
    let factor = 10f32.powf(gain_db / 20.0);
    for s in x.iter_mut() {
        *s *= factor;
    }
}
/// One-pole coefficient for a time constant in ms (non-positive is instant).
fn time_coef(ms: f32, sr: u32) -> f32 {
    (-1000.0 / (ms.max(1e-9) * sr as f32)).exp()
}
/// Peak limiter: instant attack, `release_ms` release, bounded threshold.
pub fn limiter(x: &mut [f32], sr: u32, p: &Limiter) {
    let thr = 10f32.powf(p.threshold_db / 20.0);
    let rel = time_coef(p.release_ms, sr);
    let mut env = 0.0f32;
    for s in x.iter_mut() {
        env = (env * rel).max(s.abs());
        if env > thr {
            *s *= thr / env;
        }
    }
}
/// Feed-forward peak compressor: `ratio` 1.0 leaves the signal unchanged.
pub fn compressor(x: &mut [f32], sr: u32, p: &Compressor) {
    let att = time_coef(p.attack_ms, sr);
    let rel = time_coef(p.release_ms, sr);
    let slope = 1.0 - 1.0 / p.ratio;
    let mut env = 0.0f32;
    for s in x.iter_mut() {
        let level = s.abs();
        let coef = if level > env { att } else { rel };
        env = coef * env + (1.0 - coef) * level;
        if env > 0.0 {
            let over_db = 20.0 * env.log10() - p.threshold_db;
            if over_db > 0.0 {
                *s *= 10f32.powf(-over_db * slope / 20.0);
            }
        }
    }
}
/// Feedback delay; delays under half a sample are floored to one sample.
pub fn delay(x: &mut [f32], sr: u32, p: &Delay) {
    let len = ((p.delay_seconds * sr as f32).round() as usize).max(1);
    let mut line = vec![0.0f32; len];
    let mut idx = 0usize;
    for s in x.iter_mut() {
        let delayed = line[idx];
        line[idx] = *s + delayed * p.feedback;
        *s = *s * (1.0 - p.mix) + delayed * p.mix;
        idx = (idx + 1) % len;
    }
}
/// Mono Freeverb reverb (JUCE scaling: feedback `0.7 + 0.28 * room_size`).
pub fn reverb(x: &mut [f32], sr: u32, p: &Reverb) {
    let scale = sr as f32 / 44100.0;
    let len = |t: usize| ((t as f32 * scale).round() as usize).max(1);
    let mut combs: Vec<Vec<f32>> = COMB_TUNINGS.iter().map(|&t| vec![0.0; len(t)]).collect();
    let mut aps: Vec<Vec<f32>> = ALLPASS_TUNINGS.iter().map(|&t| vec![0.0; len(t)]).collect();
    let mut cidx = [0usize; 8];
    let mut aidx = [0usize; 4];
    let mut store = [0.0f32; 8];
    let feedback = 0.7 + 0.28 * p.room_size;
    let d1 = 0.4 * p.damping;
    let (wet, dry) = (p.wet_level * 3.0, p.dry_level * 2.0);
    for s in x.iter_mut() {
        let input = *s * 0.015;
        let mut acc = 0.0f32;
        for (c, buf) in combs.iter_mut().enumerate() {
            let out = buf[cidx[c]];
            store[c] = out * (1.0 - d1) + store[c] * d1;
            buf[cidx[c]] = input + store[c] * feedback;
            cidx[c] = (cidx[c] + 1) % buf.len();
            acc += out;
        }
        for (a, buf) in aps.iter_mut().enumerate() {
            let out = buf[aidx[a]];
            buf[aidx[a]] = acc + out * 0.5;
            aidx[a] = (aidx[a] + 1) % buf.len();
            acc = out - acc;
        }
        *s = *s * dry + acc * wet;
    }
}
