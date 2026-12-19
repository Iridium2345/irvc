//! Behaviour tests for the optional parameters (no model required).

use irvc_pipeline::denoise;
use irvc_pipeline::export::{self, ExportFormat};
use irvc_pipeline::post_fx::{self, Compressor, Delay, Limiter, PostFx, Reverb};

fn tone(n: usize) -> Vec<f32> {
    (0..n)
        .map(|k| ((k as f32) * 0.05).sin() * 0.4 + ((k as f32) * 0.21).cos() * 0.05)
        .collect()
}

#[test]
fn spectral_gate_keeps_length_and_is_identity_at_zero_strength() {
    let x = tone(4096);
    assert_eq!(denoise::spectral_gate(&x, 40000, 0.0), x);
    let y = denoise::spectral_gate(&x, 40000, 0.8);
    assert_eq!(y.len(), x.len());
    assert!(y.iter().all(|v| v.is_finite()));
    assert_ne!(y, x, "strength > 0 must alter the signal");
}

#[test]
fn post_fx_chain_is_identity_when_all_effects_off() {
    let x = tone(2048);
    let mut y = x.clone();
    post_fx::apply(&mut y, 40000, &PostFx::default());
    assert_eq!(y, x);
}

#[test]
fn post_fx_effects_change_deterministically() {
    let fx = PostFx {
        reverb: Some(Reverb::default()),
        limiter: Some(Limiter::default()),
        gain_db: Some(3.0),
        compressor: Some(Compressor::default()),
        delay: Some(Delay::default()),
        ..PostFx::default()
    };
    let x = tone(8192);
    let (mut a, mut b) = (x.clone(), x.clone());
    post_fx::apply(&mut a, 40000, &fx);
    post_fx::apply(&mut b, 40000, &fx);
    assert_eq!(a, b, "post fx must be deterministic");
    assert_ne!(a, x);
    let peak = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(peak <= 1.0, "limiter keeps the peak bounded: {peak}");
}

#[test]
fn export_formats_produce_recognisable_containers() {
    let x = tone(4000);
    let wav = export::encode(ExportFormat::Wav, 40000, &x).expect("wav");
    assert_eq!(&wav[..4], b"RIFF");
    let flac = export::encode(ExportFormat::Flac, 40000, &x).expect("flac");
    assert_eq!(&flac[..4], b"fLaC");
    let mp3 = export::encode(ExportFormat::Mp3, 40000, &x).expect("mp3");
    assert!(
        mp3.len() > x.len() / 4 && (&mp3[..3] == b"ID3" || mp3[0] == 0xFF),
        "mp3 container header missing"
    );
    assert!(export::encode(ExportFormat::Wav, 0, &x).is_err());
    assert!(export::encode(ExportFormat::Wav, 40000, &[]).is_err());
}

#[test]
fn export_format_parse_accepts_known_and_rejects_others() {
    assert_eq!(ExportFormat::parse("wav").unwrap(), ExportFormat::Wav);
    assert_eq!(ExportFormat::parse("MP3").unwrap(), ExportFormat::Mp3);
    assert_eq!(ExportFormat::parse("FLAC").unwrap(), ExportFormat::Flac);
    assert!(ExportFormat::parse("ogg").is_err());
}
