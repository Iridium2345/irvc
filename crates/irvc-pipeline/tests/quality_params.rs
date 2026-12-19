//! Contract tests for the quality parameters: formant smoothing, F0 repair
//! and refinement passes.

use irvc_core::{Error, Result};
use irvc_pipeline::config::Params;
use irvc_pipeline::denoise::{DenoiseState, spectral_gate_state};
use irvc_pipeline::f0;
use irvc_pipeline::realtime::state::ProposedPitch;
use irvc_pipeline::{f0_repair, formant};

#[test]
fn formant_smooth_ema_matches_formula() {
    // 3 frames x 2 features: y[t] = (1-s)x[t] + s y[t-1], y[0] = x[0].
    let mut feats = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    formant::smooth_rows(&mut feats, 3, 2, 0.5);
    let want = [1.0f32, 2.0, 2.0, 3.0, 3.5, 4.5];
    for (i, (got, w)) in feats.iter().zip(want.iter()).enumerate() {
        assert!((got - w).abs() < 1e-6, "sample {i}: {got} != {w}");
    }
}

#[test]
fn formant_smooth_zero_is_identity() {
    let original = vec![0.3f32, -1.2, 5.0, 0.1, -7.0, 2.0];
    let mut feats = original.clone();
    formant::smooth_rows(&mut feats, 3, 2, 0.0);
    assert_eq!(feats, original);
}

#[test]
fn formant_smooth_handles_short_and_empty() {
    let mut one = vec![4.0f32, 5.0];
    formant::smooth_rows(&mut one, 1, 2, 0.9);
    assert_eq!(one, vec![4.0, 5.0]);
    let mut empty: Vec<f32> = Vec::new();
    formant::smooth_rows(&mut empty, 0, 2, 0.9);
    assert!(empty.is_empty());
}

#[test]
fn formant_stream_ema_matches_one_pass_over_overlapping_windows() {
    // 12 rows x 2 features; windows of 4 rows advancing by 2 rows (hop).
    let dim = 2usize;
    let rows = 12usize;
    let window = 4usize;
    let hop = 2usize;
    let x: Vec<f32> = (0..rows * dim).map(|i| (i as f32 * 0.7).sin()).collect();
    let mut whole = x.clone();
    formant::smooth_rows(&mut whole, rows, dim, 0.6);
    let mut state = formant::EmaState::default();
    let mut streamed = x.clone();
    let geo = formant::StreamGeo {
        t_len: window,
        dim,
        strength: 0.6,
        hop_rows: hop,
    };
    let mut start = 0usize;
    while start + window <= rows {
        let w = &mut streamed[start * dim..(start + window) * dim];
        formant::smooth_rows_stream(w, &geo, &mut state);
        start += hop;
    }
    // The last window's rows must match the one-pass EMA.
    let last = (start - hop) * dim;
    for i in last..rows * dim {
        assert!(
            (streamed[i] - whole[i]).abs() < 1e-5,
            "row sample {i}: {} != {}",
            streamed[i],
            whole[i]
        );
    }
}

#[test]
fn proposed_pitch_offset_uses_accumulated_stream_median() {
    // Windows whose individual medians would give different offsets: the
    // session offset must follow the accumulated median (the offline rule).
    let mut pp = ProposedPitch::default();
    let low = vec![110.0f32; 40];
    let high = vec![200.0f32; 40];
    let mut all = Vec::new();
    let mut key = 0;
    for round in 0..6 {
        let w: &[f32] = if round % 2 == 0 { &low } else { &high };
        all.extend_from_slice(w);
        key = pp.observe(w, 155.0);
    }
    let want = f0::proposed_pitch_up_key(&all, 155.0);
    assert_eq!(key, want, "stream offset must match the accumulated median");
    assert_eq!(pp.up_key(), want);
}

#[test]
fn denoise_floor_is_carried_across_windows() {
    let mut state = DenoiseState::default();
    let quiet: Vec<f32> = (0..4096)
        .map(|i| 0.002 * (i as f32 * std::f32::consts::TAU * 440.0 / 16000.0).sin())
        .collect();
    let loud: Vec<f32> = quiet.iter().map(|v| v * 10.0).collect();
    let _ = spectral_gate_state(&quiet, 16000, 0.5, &mut state);
    let after_quiet: Vec<f32> = state.floors().to_vec();
    assert!(!after_quiet.is_empty(), "floors must be initialized");
    let _ = spectral_gate_state(&loud, 16000, 0.5, &mut state);
    let after_loud = state.floors();
    // A carried floor moves only part of the way to the louder window's own
    // floor instead of jumping to it.
    let mut fresh = DenoiseState::default();
    let _ = spectral_gate_state(&loud, 16000, 0.5, &mut fresh);
    let local = fresh.floors();
    for ((c, l), a) in after_loud.iter().zip(local).zip(&after_quiet) {
        assert!(
            *c < *l,
            "carried floor {c} must be below the loud local floor {l}"
        );
        assert!(
            *c > *a,
            "carried floor {c} must be above the quiet floor {a}"
        );
    }
}

#[test]
fn f0_repair_fixes_octave_spike() {
    let f = [100.0f32, 100.0, 400.0, 100.0, 100.0];
    let out = f0_repair::repair(&f);
    assert_eq!(
        out,
        vec![100.0f32; 5],
        "octave spike must be pulled to 100 Hz"
    );
}

#[test]
fn f0_repair_fixes_low_outlier() {
    let f = [100.0f32, 100.0, 50.0, 100.0, 100.0];
    let out = f0_repair::repair(&f);
    assert_eq!(
        out,
        vec![100.0f32; 5],
        "halved outlier must be pulled to 100 Hz"
    );
}

#[test]
fn f0_repair_preserves_unvoiced_and_vibrato() {
    let f = [0.0f32, 100.0, 104.0, 0.0, 97.0, 103.0, 0.0];
    let out = f0_repair::repair(&f);
    assert_eq!(
        out, f,
        "vibrato within 1.5x and unvoiced frames stay unchanged"
    );
}

#[test]
fn f0_repair_short_input_unchanged() {
    let f = [100.0f32, 400.0];
    assert_eq!(f0_repair::repair(&f), f);
    let empty: [f32; 0] = [];
    assert!(f0_repair::repair(&empty).is_empty());
}

#[test]
fn refine_passes_config_accepts_zero_to_five() {
    for n in 0u32..=5 {
        let p = Params::from_toml(&format!("refine_passes = {n}\n")).expect("parse");
        assert_eq!(p.refine_passes, n);
        p.validate_config().expect("valid refine_passes");
    }
    let err = Params::from_toml("refine_passes = 6\n")
        .and_then(|p| p.validate_config())
        .unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
}

#[test]
fn new_keys_parse() {
    let p = Params::from_toml("formant_smooth = 0.4\nf0_repair = true\nrefine_passes = 3\n")
        .expect("parse");
    assert!((p.formant_smooth - 0.4).abs() < 1e-6);
    assert!(p.f0_repair);
    assert_eq!(p.refine_passes, 3);
    p.validate_config().expect("valid");
}

#[test]
#[ignore = "requires models"]
fn refine_rejected_in_realtime() -> Result<()> {
    use irvc_cpu::CpuBackend;
    use irvc_pipeline::pipeline::{OfflinePipeline, StageBackends};
    use irvc_pipeline::realtime::state::Session;
    use irvc_pipeline::{fixtures_dir, model_dir, require, share_dir};

    if require(&model_dir().join("linxi.onnx")).is_none() {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let mut p = Params::from_file(&irvc_pipeline::config_path())?;
    p.refine_passes = 1;
    p.validate_config()?;
    let pipe = OfflinePipeline::load(&model_dir(), &share_dir(), &fixtures_dir(), p.clone())?;
    let cpu = CpuBackend;
    let be = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    let mut session = Session::new(&p)?;
    let window = vec![0.0f32; p.sample_rate as usize];
    let err = pipe.window_hop(&window, &be, &mut session).unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
    Ok(())
}

#[test]
#[ignore = "requires models"]
fn offline_refine_passes_change_output() -> Result<()> {
    use irvc_cpu::CpuBackend;
    use irvc_pipeline::pipeline::{OfflinePipeline, StageBackends};
    use irvc_pipeline::{fixtures_dir, model_dir, require, share_dir, wav};

    if require(&model_dir().join("linxi.onnx")).is_none() {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let base = Params::from_file(&irvc_pipeline::config_path())?;
    let (sr, input) = wav::read_wav(&fixtures_dir().join("test_input.wav"))?;
    let cpu = CpuBackend;
    let be = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    let run = |p: Params| -> Result<Vec<f32>> {
        let pipe = OfflinePipeline::load(&model_dir(), &share_dir(), &fixtures_dir(), p)?;
        Ok(pipe.convert(&be, sr, &input)?.samples)
    };
    let mut plain = base.clone();
    plain.refine_passes = 0;
    let a = run(plain.clone())?;
    let mut refined = plain;
    refined.refine_passes = 1;
    let b = run(refined)?;
    assert_eq!(a.len(), b.len(), "refine pass keeps the output length");
    assert_ne!(a, b, "refine pass must change the output");
    Ok(())
}
