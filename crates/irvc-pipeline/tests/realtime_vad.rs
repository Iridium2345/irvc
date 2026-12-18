//! VAD state machine contract tests (no models needed).

use irvc_pipeline::realtime::vad::Vad;

fn sine(n: usize, amp: f32, freq: f32, sr: f32) -> Vec<f32> {
    (0..n)
        .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sr).sin())
        .collect()
}

#[test]
fn vad_enters_voice_above_high_threshold() {
    let mut vad = Vad::new(0.01, 0.03);
    assert!(!vad.voiced());
    let loud = sine(320, 0.5, 200.0, 16000.0);
    assert!(vad.update(&loud));
    assert!(vad.voiced());
}

#[test]
fn vad_leaves_voice_below_low_threshold() {
    let mut vad = Vad::new(0.01, 0.03);
    let loud = sine(320, 0.5, 200.0, 16000.0);
    assert!(vad.update(&loud));
    let silence = vec![0.0f32; 320];
    assert!(!vad.update(&silence));
    assert!(!vad.voiced());
}

#[test]
fn vad_hysteresis_holds_state_between_thresholds() {
    let mut vad = Vad::new(0.01, 0.03);
    let loud = sine(320, 0.5, 200.0, 16000.0);
    // RMS of amp 0.015 sine is ~0.0106: above low, below high.
    let mid = sine(320, 0.015, 200.0, 16000.0);
    assert!(vad.update(&loud));
    assert!(vad.update(&mid), "mid band must hold voiced state");
    assert!(!vad.update(&vec![0.0f32; 320]));
    assert!(!vad.update(&mid), "mid band must hold silent state");
}

#[test]
fn vad_zero_crossing_gate_rejects_alternating_noise() {
    let mut vad = Vad::new(0.01, 0.03);
    // Nyquist-rate alternating signal: high energy, zero-crossing rate 1.0.
    let noise: Vec<f32> = (0..320)
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    assert!(!vad.update(&noise), "alternating noise is not voiced");
}
