//! Offline chain parity tests: numpy rnd, faiss index blend, full golden B1.

use irvc_core::Result;
use irvc_cpu::CpuBackend;
use irvc_pipeline::config::Params;
use irvc_pipeline::index::IvfFlatIndex;
use irvc_pipeline::metrics::{max_abs_diff, pearson_r, snr_db};
use irvc_pipeline::numpy_rng::NumpyRng;
use irvc_pipeline::pipeline::{OfflinePipeline, StageBackends};
use irvc_pipeline::wav;
use irvc_pipeline::{fixtures_dir, model_dir, npy, require, share_dir};

fn params() -> Params {
    Params::from_file(&irvc_pipeline::config_path()).expect("config")
}

#[test]
fn rnd_matches_numpy_golden() -> Result<()> {
    let path = fixtures_dir().join("rnd.npy");
    let Some(path) = require(&path) else {
        eprintln!("skip: rnd.npy missing");
        return Ok(());
    };
    let golden = npy::load_npy(&path)?;
    let t_len = golden.shape[2];
    let mut rng = NumpyRng::new(42);
    let got = rng.randn_f32(192 * t_len);
    let want = golden.as_f32()?;
    let mad = max_abs_diff(want, &got);
    assert_eq!(got.len(), want.len());
    assert!(mad == 0.0, "rnd mismatch max_abs_diff={mad}");
    Ok(())
}

#[test]
#[ignore = "requires model index and golden fixtures"]
fn index_blend_matches_golden_feats() -> Result<()> {
    let p = params();
    let idx_path = model_dir().join("linxi.index");
    if !idx_path.is_file() {
        eprintln!("skip: index missing");
        return Ok(());
    }
    let raw = npy::load_npy(&fixtures_dir().join("feats_raw.npy"))?;
    let want = npy::load_npy(&fixtures_dir().join("feats.npy"))?;
    let t = raw.shape[0];
    let mut feats = raw.as_f32()?.to_vec();
    let idx = IvfFlatIndex::load(&idx_path)?;
    idx.blend(&mut feats, t, p.index_rate)?;
    let w = want.as_f32()?;
    let mad = max_abs_diff(w, &feats);
    let snr = snr_db(w, &feats);
    let pr = pearson_r(w, &feats);
    eprintln!("index blend parity: max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}");
    assert!(mad < 0.05 && snr >= 20.0, "index blend parity failed");
    Ok(())
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn offline_v1_cpu_golden_b1() -> Result<()> {
    let p = params();
    let model = model_dir();
    if !model.join("linxi.onnx").is_file()
        || !share_dir().join("rmvpe.onnx").is_file()
        || !share_dir().join("vec-768-layer-12.onnx").is_file()
    {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let (sr, input) = wav::read_wav(&fixtures_dir().join("test_input.wav"))?;
    let (gsr, golden) = wav::read_wav(&fixtures_dir().join("linxi_onnx_test.wav"))?;
    let pipe = OfflinePipeline::load(&model, &share_dir(), &fixtures_dir(), p.clone())?;
    let cpu = CpuBackend;
    let backends = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    let t = std::time::Instant::now();
    let out = pipe.convert(&backends, sr, &input)?;
    eprintln!(
        "offline cpu convert: {:.1}ms rtf={:.3} stages={:?}",
        t.elapsed().as_secs_f64() * 1000.0,
        out.metrics.rtf,
        out.metrics.stage_ms
    );
    assert_eq!(out.sample_rate, gsr);
    assert_eq!(out.samples.len(), golden.len(), "output length must match");
    let mad = max_abs_diff(&golden, &out.samples);
    let snr = snr_db(&golden, &out.samples);
    let pr = pearson_r(&golden, &out.samples);
    eprintln!("offline B1 cpu: max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}");
    assert!(
        mad < 0.05 && snr >= 20.0 && pr >= 0.98,
        "offline B1 failed: max_abs_diff={mad} snr_db={snr} pearson_r={pr}"
    );
    Ok(())
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn offline_cpu_golden_b1_without_highpass() -> Result<()> {
    let mut p = params();
    assert!(p.highpass, "fixture config enables highpass by default");
    p.highpass = false;
    let model = model_dir();
    if !model.join("linxi.onnx").is_file() {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let (sr, input) = wav::read_wav(&fixtures_dir().join("test_input.wav"))?;
    let (gsr, golden) = wav::read_wav(&fixtures_dir().join("linxi_onnx_test_nohp.wav"))?;
    let pipe = OfflinePipeline::load(&model, &share_dir(), &fixtures_dir(), p)?;
    let cpu = CpuBackend;
    let backends = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    let out = pipe.convert(&backends, sr, &input)?;
    assert_eq!(out.sample_rate, gsr);
    assert_eq!(out.samples.len(), golden.len(), "output length must match");
    let mad = max_abs_diff(&golden, &out.samples);
    let snr = snr_db(&golden, &out.samples);
    let pr = pearson_r(&golden, &out.samples);
    eprintln!(
        "offline B1 cpu (highpass=false): max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}"
    );
    assert!(
        mad < 0.05 && snr >= 20.0 && pr >= 0.98,
        "offline B1 (highpass=false) failed: max_abs_diff={mad} snr_db={snr} pearson_r={pr}"
    );
    Ok(())
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn offline_cpu_deterministic() -> Result<()> {
    let p = params();
    let model = model_dir();
    if !model.join("linxi.onnx").is_file() {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let (sr, input) = wav::read_wav(&fixtures_dir().join("test_input.wav"))?;
    let pipe = OfflinePipeline::load(&model, &share_dir(), &fixtures_dir(), p)?;
    let cpu = CpuBackend;
    let backends = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    let a = pipe.convert(&backends, sr, &input)?;
    let b = pipe.convert(&backends, sr, &input)?;
    assert_eq!(a.samples.len(), b.samples.len());
    let diff = a
        .samples
        .iter()
        .zip(b.samples.iter())
        .filter(|(x, y)| x != y)
        .count();
    eprintln!(
        "cpu determinism: {diff} differing samples of {}",
        a.samples.len()
    );
    assert_eq!(diff, 0, "cpu backend must be bitwise deterministic");
    Ok(())
}

fn run_with(p: Params) -> Result<irvc_pipeline::pipeline::ConvertResult> {
    let (sr, input) = wav::read_wav(&fixtures_dir().join("test_input.wav"))?;
    let pipe = OfflinePipeline::load(&model_dir(), &share_dir(), &fixtures_dir(), p)?;
    let cpu = CpuBackend;
    let backends = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    pipe.convert(&backends, sr, &input)
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn offline_extra_params_end_to_end() -> Result<()> {
    if !model_dir().join("linxi.onnx").is_file() {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let base = params();
    let plain = run_with(base.clone())?;
    let mut rs = base.clone();
    rs.resample_sr = 44100;
    let out = run_with(rs)?;
    assert_eq!(out.sample_rate, 44100);
    let want = (plain.samples.len() as f64 * 44100.0 / 40000.0).round() as usize;
    assert!((out.samples.len() as isize - want as isize).abs() <= 1);
    let mut s = base.clone();
    s.sid = 1;
    let with_sid = run_with(s)?;
    assert_ne!(
        plain.samples, with_sid.samples,
        "sid must reach the generator"
    );
    let mut ep = base.clone();
    ep.clean_audio = true;
    ep.post_process = true;
    ep.post = irvc_pipeline::post_fx::PostFx {
        reverb: Some(Default::default()),
        limiter: Some(Default::default()),
        gain_db: Some(1.0),
        compressor: Some(Default::default()),
        delay: Some(Default::default()),
        ..Default::default()
    };
    let fx = run_with(ep)?;
    assert_ne!(fx.samples, plain.samples, "clean/post must change output");
    Ok(())
}
