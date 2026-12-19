//! VAD contract tests (no models needed): thresholds are multiples of the
//! tracked noise floor, so any input gain gives the same gate decisions.

use irvc_pipeline::realtime::vad::Vad;

const SR: u32 = 48000;
const BLOCK_MS: u32 = 50;

fn blocks(sig: &[f32]) -> Vec<&[f32]> {
    let n = (SR * BLOCK_MS / 1000) as usize;
    sig.chunks(n).collect()
}

/// Deterministic noise-like ambient at `amp` RMS.
fn ambient(n: usize, amp: f32) -> Vec<f32> {
    let mut s = 0x1234_5678u32;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / 16_777_216.0 - 0.5) * amp * 3.464
        })
        .collect()
}

/// Speech-like signal: 220 Hz carrier amplitude-modulated at 4 Hz.
fn speech(n: usize, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = i as f32 / SR as f32;
            let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
            amp * env * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
        })
        .collect()
}

fn feed(vad: &mut Vad, sig: &[f32]) -> Vec<bool> {
    blocks(sig).iter().map(|b| vad.update(b)).collect()
}

#[test]
fn quiet_and_loud_speech_both_open_the_gate() {
    let _n = SR as usize * 3;
    for gain in [1.0f32, 0.2, 0.05, 0.01] {
        let mut sig = ambient(SR as usize, 0.0003 * gain);
        sig.extend(speech(SR as usize * 2, 0.02 * gain));
        let mut vad = Vad::new(2.0, 4.0, BLOCK_MS);
        let out = feed(&mut vad, &sig);
        let tail_on = out[out.len() - 10..].iter().filter(|&&v| v).count();
        assert!(
            tail_on >= 8,
            "gain {gain}: speech must be voiced near the end, got {tail_on}/10"
        );
        assert!(
            out[..10].iter().all(|&v| !v),
            "gain {gain}: ambient must stay unvoiced"
        );
    }
}

#[test]
fn ambient_noise_never_opens_the_gate() {
    let sig = ambient(SR as usize * 3, 0.0004);
    let mut vad = Vad::new(2.0, 4.0, BLOCK_MS);
    let out = feed(&mut vad, &sig);
    assert!(out.iter().all(|&v| !v), "ambient opened the gate");
}

#[test]
fn sparse_keyboard_clicks_never_open_the_gate() {
    // 10 ms bursts every 250 ms over 3 s of ambient noise.
    let n = SR as usize * 3;
    let mut sig = ambient(n, 0.0003);
    let burst = (SR / 100) as usize;
    let period = SR as usize / 4;
    for start in (0..n - burst).step_by(period) {
        for (k, v) in sig[start..start + burst].iter_mut().enumerate() {
            *v += 0.05 * (2.0 * std::f32::consts::PI * 900.0 * k as f32 / SR as f32).sin();
        }
    }
    let mut vad = Vad::new(2.0, 4.0, BLOCK_MS);
    let out = feed(&mut vad, &sig);
    assert!(
        out.iter().all(|&v| !v),
        "keyboard clicks opened the gate at {} blocks",
        out.iter().filter(|&&v| v).count()
    );
}

#[test]
fn zero_crossing_gate_rejects_alternating_noise() {
    let mut vad = Vad::new(2.0, 4.0, BLOCK_MS);
    let _ = vad.update(&ambient((SR * BLOCK_MS / 1000) as usize, 0.0003));
    // Nyquist-rate alternating signal: high energy, zero-crossing rate 1.0.
    let n = (SR * BLOCK_MS / 1000) as usize;
    let mut opened = false;
    for _ in 0..40 {
        let alt: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
            .collect();
        opened |= vad.update(&alt);
    }
    assert!(!opened, "alternating noise must never open the gate");
}

#[test]
fn gate_closes_after_speech_ends() {
    let n = SR as usize * 2;
    let mut sig = ambient(n, 0.0003);
    sig.extend(speech(n, 0.02));
    sig.extend(ambient(n, 0.0003));
    let mut vad = Vad::new(2.0, 4.0, BLOCK_MS);
    let out = feed(&mut vad, &sig);
    let per_2s = n / (SR as usize * BLOCK_MS as usize / 1000);
    let speech_end = 2 * per_2s;
    assert!(out[speech_end - 5..speech_end].iter().any(|&v| v));
    assert!(
        out[out.len() - 10..].iter().all(|&v| !v),
        "gate must close again on ambient"
    );
}
