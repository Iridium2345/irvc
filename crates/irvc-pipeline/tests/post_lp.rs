//! Lowpass effect contract: passband kept, stopband attenuated, deterministic.

use irvc_pipeline::post_fx::{self, Lowpass, PostFx};

const SR: u32 = 40000;

fn sine(n: usize, freq: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / SR as f32).sin() * 0.5)
        .collect()
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

#[test]
fn passband_is_kept_and_stopband_is_attenuated() {
    let p = Lowpass { cutoff_hz: 8000.0 };
    let fx = PostFx {
        lowpass: Some(p),
        ..PostFx::default()
    };
    // 1 kHz, well inside the passband: level within 2%.
    let low = sine(16000, 1000.0);
    let mut kept = low.clone();
    post_fx::apply(&mut kept, SR, &fx);
    let tail = &kept[4000..];
    let ratio_low = rms(tail) / rms(&low[4000..]);
    assert!(
        (0.98..1.02).contains(&ratio_low),
        "passband ratio {ratio_low}"
    );

    // 16 kHz, two octaves above the 8 kHz cutoff at 40 kHz rate. Bilinear
    // warping puts the digital response here near -25 dB (about 0.056x).
    let high = sine(16000, 16000.0);
    let mut cut = high.clone();
    post_fx::apply(&mut cut, SR, &fx);
    let tail = &cut[4000..];
    let ratio_high = rms(tail) / rms(&high[4000..]);
    assert!(
        (0.02..0.09).contains(&ratio_high),
        "stopband ratio {ratio_high} should be near 0.056"
    );
}

#[test]
fn off_chain_is_identity_and_lowpass_is_deterministic() {
    let x = sine(4096, 3000.0);
    let mut untouched = x.clone();
    post_fx::apply(&mut untouched, SR, &PostFx::default());
    assert_eq!(untouched, x);
    let fx = PostFx {
        lowpass: Some(Lowpass::default()),
        ..PostFx::default()
    };
    let (mut a, mut b) = (x.clone(), x.clone());
    post_fx::apply(&mut a, SR, &fx);
    post_fx::apply(&mut b, SR, &fx);
    assert_eq!(a, b, "lowpass must be deterministic");
    assert_ne!(a, x);
    assert!(a.iter().all(|v| v.is_finite()));
}

#[test]
fn lowpass_passes_dc_and_keeps_length() {
    let fx = PostFx {
        lowpass: Some(Lowpass { cutoff_hz: 8000.0 }),
        ..PostFx::default()
    };
    let mut x = vec![0.25f32; 8000];
    post_fx::apply(&mut x, SR, &fx);
    assert_eq!(x.len(), 8000);
    assert!((x[7999] - 0.25).abs() < 1e-3, "dc drifted: {}", x[7999]);
}
