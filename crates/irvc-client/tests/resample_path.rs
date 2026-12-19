//! Client-side resampling path: 48 kHz device <-> 40 kHz model blocks.

use irvc_client::resample_blocks::{BlockPlan, to_device, to_model};

#[test]
fn block_geometry_is_integer_for_standard_rates() {
    let plan = BlockPlan::new(48000, 40000, 50).expect("plan");
    assert_eq!(plan.dev_block(), 960);
    assert_eq!(plan.model_block(), 2000);
    assert_eq!(plan.dev_per_model_block(), 2400);
}

#[test]
fn roundtrip_preserves_sine_amplitude() {
    let sr_dev = 48000u32;
    let sr_model = 40000u32;
    let n = 48000usize;
    let f = 440.0f32;
    let sine: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / sr_dev as f32).sin() * 0.5)
        .collect();
    let model = to_model(&sine, sr_dev, sr_model).expect("to_model");
    let want = (n as u64 * sr_model as u64 / sr_dev as u64) as usize;
    assert!((model.len() as isize - want as isize).abs() <= 1);
    let back = to_device(&model, sr_model, sr_dev).expect("to_device");
    assert!((back.len() as isize - n as isize).abs() <= 2);
    // Skip edges (resampler filters): interior amplitude must survive.
    let skip = 2000usize;
    let tail = back.len() - 2000;
    let rms_in = (sine[skip..n - 2000]
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        / (n - 4000) as f64)
        .sqrt();
    let rms_back = (back[skip..tail]
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        / (tail - skip) as f64)
        .sqrt();
    assert!(
        (rms_back - rms_in).abs() / rms_in < 0.02,
        "roundtrip amplitude drifted: in {rms_in:.4} back {rms_back:.4}"
    );
}

#[test]
fn identity_rate_is_exact() {
    let x: Vec<f32> = (0..1000).map(|i| i as f32 * 0.001).collect();
    let m = to_model(&x, 40000, 40000).expect("to_model");
    assert_eq!(m, x);
    let d = to_device(&m, 40000, 40000).expect("to_device");
    assert_eq!(d, x);
}
