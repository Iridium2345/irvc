//! Stage parity tests against golden fixtures (contentvec, generator).

mod common;

use std::collections::HashMap;
use std::path::Path;

use common::{generator_feeds, golden, protect_feats};
use irvc_core::{Result, Tensor};
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_pipeline::config::Params;
use irvc_pipeline::metrics::{max_abs_diff, pearson_r, snr_db};
use irvc_pipeline::{fixtures_dir, model_dir, require, share_dir};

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

#[test]
#[ignore = "requires golden fixtures and models"]
fn stage_generator_parity() -> Result<()> {
    let model = model_dir().join("linxi.onnx");
    let Some(model) = require(&model) else {
        eprintln!("skip: generator model missing");
        return Ok(());
    };
    let feats = golden("feats.npy").expect("feats.npy");
    let raw = golden("feats_raw.npy").expect("feats_raw.npy");
    let pitch = golden("pitch.npy").expect("pitch.npy");
    let pitchf = golden("pitchf.npy").expect("pitchf.npy");
    let rnd = golden("rnd.npy").expect("rnd.npy");
    let ref_out = golden("out_pre_rms.npy").expect("out_pre_rms.npy");
    let p = Params::from_file(&irvc_pipeline::config_path())?;
    let t_len = feats.shape[0];
    let feats_v = feats.as_f32()?;
    let mut smoothed = feats_v.to_vec();
    irvc_pipeline::formant::smooth_rows(&mut smoothed, t_len, 768, p.formant_smooth);
    let pitchf_v = pitchf.as_f32()?;
    let protected = protect_feats(&smoothed, raw.as_f32()?, pitchf_v, p.protect);
    let g = Graph::from_file(&model, 42)?;
    let feeds = generator_feeds(t_len, protected, &pitch, pitchf_v, &rnd)?;
    let t = std::time::Instant::now();
    let out = g.run(&feeds, &CpuBackend)?;
    eprintln!("generator run {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);
    let audio = out.get("audio").expect("audio output");
    let av = audio.as_f32()?;
    eprintln!("audio shape={:?} (len {})", audio.shape, av.len());
    verify_generator_audio(av, &ref_out)
}

fn verify_generator_audio(av: &[f32], ref_out: &Tensor) -> Result<()> {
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

fn rmvpe_pitch(
    model: &Path,
    basis: &[f32],
    wav40p: &Tensor,
    p: &Params,
) -> Result<(Vec<f32>, Vec<i64>)> {
    let t = std::time::Instant::now();
    let wav16 = irvc_pipeline::resample::resample(wav40p.as_f32()?, 40000, 16000)?;
    let wav16 = irvc_pipeline::audio::highpass_16k(&wav16).expect("highpass");
    eprintln!(
        "rmvpe resample: len={} in {:.1}ms",
        wav16.len(),
        t.elapsed().as_secs_f64() * 1000.0
    );
    let t = std::time::Instant::now();
    let (mel, n_frames) = irvc_pipeline::mel::log_mel(&wav16, basis)?;
    eprintln!(
        "rmvpe mel: frames={n_frames} in {:.1}ms",
        t.elapsed().as_secs_f64() * 1000.0
    );
    let g = Graph::from_file(model, 42)?;
    let t = std::time::Instant::now();
    let f0 = irvc_pipeline::f0::run_rmvpe(&g, &CpuBackend, &mel, n_frames)?;
    eprintln!(
        "rmvpe graph+decode: frames={} in {:.1}ms",
        f0.len(),
        t.elapsed().as_secs_f64() * 1000.0
    );
    let pitch_len = wav40p.numel() / 400;
    let mut pitchf = irvc_pipeline::f0::interp_uniform(&f0, pitch_len);
    if p.filter_radius >= 3 {
        pitchf = irvc_pipeline::f0::median_filter(&pitchf, p.filter_radius);
    }
    if p.f0_repair {
        pitchf = irvc_pipeline::f0_repair::repair(&pitchf);
    }
    let mult = 2.0f64.powf(p.pitch as f64 / 12.0) as f32;
    if mult != 1.0 {
        for v in pitchf.iter_mut() {
            *v *= mult;
        }
    }
    let pitch = irvc_pipeline::f0::quantize_pitch(&pitchf, 0);
    Ok((pitchf, pitch))
}

fn verify_rmvpe(
    pitchf: &[f32],
    pitch: &[i64],
    ref_pitchf: &Tensor,
    ref_pitch: &Tensor,
) -> Result<()> {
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
    let p = Params::from_file(&irvc_pipeline::config_path())?;
    let (pitchf, pitch) = rmvpe_pitch(&model, &basis, &wav40p, &p)?;
    verify_rmvpe(&pitchf, &pitch, &ref_pitchf, &ref_pitch)
}
