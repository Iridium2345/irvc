//! Post-processing chain (`post_process`): reverb, limiter, gain, compressor,
//! delay in Pedalboard order; `Some` selects an effect in [`PostFx`].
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
#[cfg(test)]
mod tests {
    use super::*;
    fn sine(n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|i| amp * (i as f32 * 0.1).sin()).collect()
    }
    fn peak(x: &[f32]) -> f32 {
        x.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    }
    #[test]
    fn off_chain_is_identity_and_gain_scales_by_db() {
        let orig = sine(32, 0.5);
        let mut x = orig.clone();
        apply(&mut x, 8000, &PostFx::default());
        assert_eq!(x, orig);
        let fx = PostFx {
            gain_db: Some(-6.0206),
            ..PostFx::default()
        };
        apply(&mut x, 8000, &fx);
        assert!((peak(&x) - peak(&orig) * 0.5).abs() < 1e-3);
    }
    #[test]
    fn limiter_bounds_peaks_and_leaves_quiet_signal() {
        let p = Limiter::default();
        let thr = 10f32.powf(p.threshold_db / 20.0);
        let mut loud = sine(400, 1.0);
        limiter(&mut loud, 8000, &p);
        let pk = peak(&loud);
        assert!(pk <= thr + 1e-4 && pk > thr * 0.9, "peak {pk} thr {thr}");
        let quiet = sine(64, 0.1);
        let mut copy = quiet.clone();
        limiter(&mut copy, 8000, &p);
        assert_eq!(quiet, copy);
    }
    #[test]
    fn compressor_ratio_one_is_identity_and_reduces_above_threshold() {
        let orig = sine(128, 0.7);
        let mut x = orig.clone();
        compressor(&mut x, 8000, &Compressor::default());
        assert_eq!(orig, x);
        let p = Compressor {
            threshold_db: -6.0,
            ratio: 4.0,
            attack_ms: 0.1,
            release_ms: 10.0,
        };
        let mut dc = vec![1.0f32; 400];
        compressor(&mut dc, 8000, &p);
        let want = 10f32.powf(-6.0 * 0.75 / 20.0);
        assert!((dc[399] - want).abs() < 0.02, "{} vs {want}", dc[399]);
    }
    #[test]
    fn delay_produces_decaying_controlled_echoes() {
        let p = Delay {
            delay_seconds: 0.001,
            feedback: 0.5,
            mix: 0.5,
        };
        let mut x = vec![0.0f32; 4];
        x[0] = 1.0;
        delay(&mut x, 1000, &p);
        assert_eq!(x, [0.5, 0.5, 0.25, 0.125]);
    }
    #[test]
    fn reverb_dry_passthrough_and_wet_tail_arrives_after_comb_delay() {
        let mut dry = sine(512, 0.3);
        let want = dry.clone();
        let dry_fx = Reverb {
            wet_level: 0.0,
            dry_level: 0.5,
            ..Reverb::default()
        };
        reverb(&mut dry, 44100, &dry_fx);
        assert_eq!(dry, want);
        let wet_fx = Reverb {
            wet_level: 1.0,
            dry_level: 0.0,
            ..Reverb::default()
        };
        let mut imp = vec![0.0f32; 4096];
        imp[0] = 1.0;
        let mut out = imp.clone();
        reverb(&mut out, 44100, &wet_fx);
        assert!(out[..1116].iter().all(|v| *v == 0.0));
        let tail: f32 = out[1116..].iter().map(|v| v * v).sum();
        assert!(tail > 1e-6, "no wet tail: {tail}");
        let mut again = imp;
        reverb(&mut again, 44100, &wet_fx);
        assert_eq!(out, again);
    }
}
