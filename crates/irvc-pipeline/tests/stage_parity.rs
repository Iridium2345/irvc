//! Stage parity tests against golden fixtures (contentvec, generator).

use std::collections::HashMap;

use irvc_core::{Result, Tensor};
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_pipeline::metrics::{max_abs_diff, pearson_r, snr_db};
use irvc_pipeline::{fixtures_dir, model_dir, npy, require, share_dir};

fn golden(name: &str) -> Option<Tensor> {
    let p = fixtures_dir().join(name);
    require(&p).map(|p| npy::load_npy(&p).expect("load npy"))
}

fn feed_f32(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
    Tensor::new_f32(shape, data).expect("tensor")
}

#[test]
#[ignore = "requires golden fixtures and models"]
fn stage_contentvec_parity() -> Result<()> {
    let model = share_dir().join("vec-768-layer-12.onnx");
    let Some(model) = require(&model) else {
        eprintln!("skip: contentvec model missing");
        return Ok(());
    };
    let wav16 = golden("wav_16k_padded.npy").expect("wav_16k_padded.npy");
    let ref_feats = golden("feats_raw.npy").expect("feats_raw.npy");
    let n = wav16.numel();
    let g = Graph::from_file(&model, 42)?;
    let mut feeds = HashMap::new();
    feeds.insert(
        "source".to_string(),
        feed_f32(vec![1, 1, n], wav16.as_f32()?.to_vec()),
    );
    let t = std::time::Instant::now();
    let out = g.run(&feeds, &CpuBackend)?;
    eprintln!("contentvec run {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);
    let embed = out.get("embed").expect("embed output");
    let es = embed.as_f32()?;
    eprintln!(
        "embed shape={:?}, expected feats_raw {:?}",
        embed.shape, ref_feats.shape
    );
    let seq = ref_feats.shape[0] / 2;
    let dim = ref_feats.shape[1];
    assert_eq!(dim, 768, "feats_raw dim");
    let mut est = vec![0.0f32; ref_feats.numel()];
    for ti in 0..seq {
        for d in 0..dim {
            let v = es[ti * dim + d];
            est[(2 * ti) * dim + d] = v;
            est[(2 * ti + 1) * dim + d] = v;
        }
    }
    let r = ref_feats.as_f32()?;
    let mad = max_abs_diff(r, &est);
    let snr = snr_db(r, &est);
    let pr = pearson_r(r, &est);
    eprintln!("contentvec parity: max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}");
    Ok(())
}

fn protect_feats(feats: &[f32], pitchf: &[f32], protect: f32) -> Vec<f32> {
    let t = pitchf.len();
    let mut out = feats.to_vec();
    for i in 0..t {
        let m = if pitchf[i] > 0.0 { 1.0 } else { protect };
        for d in 0..768 {
            out[i * 768 + d] *= m;
        }
    }
    out
}

#[test]
#[ignore = "requires golden fixtures and models"]
fn stage_generator_parity() -> Result<()> {
    let model = model_dir().join("linxi.onnx");
    let Some(model) = require(&model) else {
        eprintln!("skip: generator model missing");
        return Ok(());
    };
    let feats = golden("feats.npy").expect("feats.npy");
    let pitch = golden("pitch.npy").expect("pitch.npy");
    let pitchf = golden("pitchf.npy").expect("pitchf.npy");
    let rnd = golden("rnd.npy").expect("rnd.npy");
    let ref_out = golden("out_pre_rms.npy").expect("out_pre_rms.npy");
    let t_len = feats.shape[0];
    let protect = 0.33f32;
    let feats_v = feats.as_f32()?;
    let pitchf_v = pitchf.as_f32()?;
    let protected = protect_feats(feats_v, pitchf_v, protect);
    let g = Graph::from_file(&model, 42)?;
    let mut feeds = HashMap::new();
    feeds.insert(
        "phone".to_string(),
        feed_f32(vec![1, t_len, 768], protected),
    );
    feeds.insert(
        "phone_lengths".to_string(),
        Tensor::new_i64(vec![1], vec![t_len as i64])?,
    );
    feeds.insert(
        "pitch".to_string(),
        Tensor::new_i64(vec![1, t_len], pitch.as_i64()?.to_vec())?,
    );
    feeds.insert(
        "pitchf".to_string(),
        feed_f32(vec![1, t_len], pitchf_v.to_vec()),
    );
    feeds.insert("ds".to_string(), Tensor::new_i64(vec![1], vec![0])?);
    feeds.insert(
        "rnd".to_string(),
        feed_f32(vec![1, 192, t_len], rnd.as_f32()?.to_vec()),
    );
    let t = std::time::Instant::now();
    let out = g.run(&feeds, &CpuBackend)?;
    eprintln!("generator run {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);
    let audio = out.get("audio").expect("audio output");
    let av = audio.as_f32()?;
    eprintln!("audio shape={:?} (len {})", audio.shape, av.len());
    let pad = 120000usize;
    let n_out = ref_out.numel();
    assert!(
        av.len() >= pad + n_out,
        "generator output too short: {}",
        av.len()
    );
    let trimmed = &av[pad..pad + n_out];
    let r = ref_out.as_f32()?;
    let mad = max_abs_diff(r, trimmed);
    let snr = snr_db(r, trimmed);
    let pr = pearson_r(r, trimmed);
    eprintln!("generator parity: max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}");
    assert!(
        mad < 0.05 && snr >= 20.0 && pr >= 0.98,
        "generator B1 failed: max_abs_diff={mad} snr_db={snr} pearson_r={pr}"
    );
    Ok(())
}

#[test]
#[ignore = "requires golden fixtures and models"]
fn stage_resample_parity() -> Result<()> {
    let wav40 = golden("wav_40k.npy").expect("wav_40k.npy");
    let wav16p = golden("wav_16k_padded.npy").expect("wav_16k_padded.npy");
    let x = wav40.as_f32()?;
    let r = irvc_pipeline::resample::resample(x, 40000, 16000)?;
    let g16 = wav16p.as_f32()?;
    let pad = 48000usize; // 3 s reflect pad at 16 kHz
    let ref_slice = &g16[pad..pad + r.len()];
    let mad = max_abs_diff(ref_slice, &r);
    let snr = snr_db(ref_slice, &r);
    let pr = pearson_r(ref_slice, &r);
    eprintln!(
        "resample 40k->16k: len={} max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}",
        r.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires golden fixtures and models"]
fn stage_rmvpe_parity() -> Result<()> {
    let model = share_dir().join("rmvpe.onnx");
    let Some(model) = require(&model) else {
        eprintln!("skip: rmvpe model missing");
        return Ok(());
    };
    let basis_path = fixtures_dir().join("mel_basis_htk.npy");
    let basis = irvc_pipeline::mel::load_basis(&basis_path)?;
    let wav40p = golden("wav_40k_padded.npy").expect("wav_40k_padded.npy");
    let ref_pitchf = golden("pitchf.npy").expect("pitchf.npy");
    let ref_pitch = golden("pitch.npy").expect("pitch.npy");
    let t = std::time::Instant::now();
    let wav16 = irvc_pipeline::resample::resample(wav40p.as_f32()?, 40000, 16000)?;
    eprintln!(
        "rmvpe resample: len={} in {:.1}ms",
        wav16.len(),
        t.elapsed().as_secs_f64() * 1000.0
    );
    let t = std::time::Instant::now();
    let (mel, n_frames) = irvc_pipeline::mel::log_mel(&wav16, &basis)?;
    eprintln!(
        "rmvpe mel: frames={n_frames} in {:.1}ms",
        t.elapsed().as_secs_f64() * 1000.0
    );
    let g = Graph::from_file(&model, 42)?;
    let t = std::time::Instant::now();
    let f0 = irvc_pipeline::f0::run_rmvpe(&g, &CpuBackend, &mel, n_frames)?;
    eprintln!(
        "rmvpe graph+decode: frames={} in {:.1}ms",
        f0.len(),
        t.elapsed().as_secs_f64() * 1000.0
    );
    let pitch_len = wav40p.numel() / 400;
    let pitchf = irvc_pipeline::f0::interp_uniform(&f0, pitch_len);
    let pitchf = irvc_pipeline::f0::median_filter3(&pitchf);
    let pitch = irvc_pipeline::f0::quantize_pitch(&pitchf, 0);
    let tlen = ref_pitchf.numel();
    let pf = &pitchf[..tlen.min(pitchf.len())];
    let r = ref_pitchf.as_f32()?;
    let mad = max_abs_diff(r, pf);
    let snr = snr_db(r, pf);
    let pr = pearson_r(r, pf);
    let rp = ref_pitch.as_i64()?;
    let mismatches = (0..tlen)
        .filter(|&i| i >= pitch.len() || pitch[i] != rp[i])
        .count();
    eprintln!(
        "rmvpe parity: pitchf max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}; pitch mismatches={mismatches}/{tlen}"
    );
    let worst = r
        .iter()
        .zip(pf)
        .map(|(&a, &b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        worst <= 1e-3,
        "rmvpe pitchf relative error {worst} exceeds 0.1% tolerance"
    );
    assert_eq!(
        mismatches, 0,
        "rmvpe pitch integer frames must match golden"
    );
    Ok(())
}
