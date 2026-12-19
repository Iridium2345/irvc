//! Contract tests for the quality parameters: formant smoothing, F0 repair
//! and refinement passes.

use irvc_core::{Error, Result};
use irvc_pipeline::config::Params;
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
