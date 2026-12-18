//! DC-block high-pass parity against the scipy `sosfiltfilt` fixture.

use irvc_pipeline::{audio, fixtures_dir, npy};

fn fixture() -> Vec<f32> {
    let path = fixtures_dir().join("highpass_filtfilt_16k.npy");
    let t = npy::load_npy(&path).expect("highpass fixture");
    t.as_f32().expect("f32 fixture").to_vec()
}

fn fixture_input(n: usize) -> Vec<f32> {
    (0..n).map(|k| ((k as f32) * 0.013).sin() * 0.5).collect()
}

#[test]
fn highpass_matches_scipy_fixture() {
    let want = fixture();
    let got = audio::highpass_16k(&fixture_input(want.len())).expect("highpass");
    assert_eq!(got.len(), want.len(), "length must be preserved");
    let max_diff = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "highpass differs from scipy fixture: max abs diff {max_diff}"
    );
}

#[test]
fn highpass_removes_dc_and_preserves_length() {
    let n = 4000usize;
    let mut x: Vec<f32> = (0..n).map(|k| ((k as f32) * 0.02).sin() * 0.2).collect();
    for v in &mut x {
        *v += 0.3;
    }
    let y = audio::highpass_16k(&x).expect("highpass");
    assert_eq!(y.len(), n);
    let head: f32 = y[n - 400..].iter().sum::<f32>() / 400.0;
    assert!(
        head.abs() < 0.02,
        "DC offset must be blocked, tail mean {head}"
    );
}

#[test]
fn highpass_rejects_input_too_short_for_the_padding() {
    let x = vec![0.5f32, -0.25, 0.125];
    let err = audio::highpass_16k(&x).unwrap_err();
    assert!(
        matches!(err, irvc_core::Error::Params(_)),
        "expected params error, got {err:?}"
    );
    assert!(matches!(
        audio::highpass_16k(&[]),
        Err(irvc_core::Error::Params(_))
    ));
}
