//! Post-processing chain unit tests (moved out of `post_fx.rs` to keep the
//! source file under the scale limit).

use irvc_pipeline::post_fx::{
    self, Compressor, Delay, Limiter, PostFx, Reverb, compressor, delay, limiter, reverb,
};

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
    post_fx::apply(&mut x, 8000, &PostFx::default());
    assert_eq!(x, orig);
    let fx = PostFx {
        gain_db: Some(-6.0206),
        ..PostFx::default()
    };
    post_fx::apply(&mut x, 8000, &fx);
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
