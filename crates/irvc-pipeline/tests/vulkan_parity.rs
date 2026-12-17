//! Vulkan backend parity: generator stage and full offline chain B1 gates.

use std::collections::HashMap;

use irvc_core::{Result, Tensor};
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_pipeline::config::Params;
use irvc_pipeline::metrics::{max_abs_diff, pearson_r, snr_db};
use irvc_pipeline::npy;
use irvc_pipeline::pipeline::{OfflinePipeline, StageBackends};
use irvc_pipeline::{fixtures_dir, model_dir, require, share_dir, wav};
use irvc_vulkan::VulkanBackend;

fn golden(name: &str) -> Option<Tensor> {
    let p = fixtures_dir().join(name);
    require(&p).map(|p| npy::load_npy(&p).expect("load npy"))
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
#[ignore = "requires golden fixtures, models and a Vulkan device"]
fn vulkan_generator_parity() -> Result<()> {
    let model = model_dir().join("linxi.onnx");
    let Some(model) = require(&model) else {
        eprintln!("skip: generator model missing");
        return Ok(());
    };
    let vk = match VulkanBackend::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            return Ok(());
        }
    };
    eprintln!("vulkan device: {}", vk.device_name()?);
    let feats = golden("feats.npy").expect("feats.npy");
    let pitch = golden("pitch.npy").expect("pitch.npy");
    let pitchf = golden("pitchf.npy").expect("pitchf.npy");
    let rnd = golden("rnd.npy").expect("rnd.npy");
    let ref_out = golden("out_pre_rms.npy").expect("out_pre_rms.npy");
    let t_len = feats.shape[0];
    let feats_v = feats.as_f32()?;
    let pitchf_v = pitchf.as_f32()?;
    let protected = protect_feats(feats_v, pitchf_v, 33.0 / 100.0);
    let g = Graph::from_file(&model, 42)?;
    let mut feeds = HashMap::new();
    feeds.insert(
        "phone".to_string(),
        Tensor::new_f32(vec![1, t_len, 768], protected)?,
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
        Tensor::new_f32(vec![1, t_len], pitchf_v.to_vec())?,
    );
    feeds.insert("ds".to_string(), Tensor::new_i64(vec![1], vec![0])?);
    feeds.insert(
        "rnd".to_string(),
        Tensor::new_f32(vec![1, 192, t_len], rnd.as_f32()?.to_vec())?,
    );
    let t = std::time::Instant::now();
    let out = g.run(&feeds, &vk)?;
    eprintln!(
        "vulkan generator run {:.1}ms",
        t.elapsed().as_secs_f64() * 1000.0
    );
    let audio = out.get("audio").expect("audio output");
    let av = audio.as_f32()?;
    let pad = 120000usize;
    let n_out = ref_out.numel();
    assert!(av.len() >= pad + n_out, "generator output too short");
    let trimmed = &av[pad..pad + n_out];
    let r = ref_out.as_f32()?;
    let mad = max_abs_diff(r, trimmed);
    let snr = snr_db(r, trimmed);
    let pr = pearson_r(r, trimmed);
    eprintln!("vulkan generator parity: max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}");
    assert!(
        mad < 0.05 && snr >= 20.0 && pr >= 0.98,
        "vulkan generator B1 failed: max_abs_diff={mad} snr_db={snr} pearson_r={pr}"
    );
    Ok(())
}

#[test]
#[ignore = "requires models, golden fixtures and a Vulkan device"]
fn offline_v3_vulkan_golden_b1() -> Result<()> {
    let p = Params::from_file(&fixtures_dir().join("params.json"))?;
    let model = model_dir();
    if !model.join("linxi.onnx").is_file()
        || !share_dir().join("rmvpe.onnx").is_file()
        || !share_dir().join("vec-768-layer-12.onnx").is_file()
    {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let vk = VulkanBackend::new()?;
    eprintln!("vulkan device: {}", vk.device_name()?);
    let (sr, input) = wav::read_wav(&fixtures_dir().join("test_input.wav"))?;
    let (gsr, golden) = wav::read_wav(&fixtures_dir().join("linxi_onnx_test.wav"))?;
    let pipe = OfflinePipeline::load(&model, &share_dir(), &fixtures_dir(), p)?;
    let backends = StageBackends {
        features: &vk,
        f0: &vk,
        generator: &vk,
    };
    let t = std::time::Instant::now();
    let res = pipe.convert(&backends, sr, &input)?;
    eprintln!(
        "vulkan convert {:.1}ms rtf={:.3} stages={:?}",
        t.elapsed().as_secs_f64() * 1000.0,
        res.metrics.rtf,
        res.metrics.stage_ms
    );
    assert_eq!(res.sample_rate, gsr);
    assert_eq!(res.samples.len(), golden.len(), "output length must match");
    let mad = max_abs_diff(&golden, &res.samples);
    let snr = snr_db(&golden, &res.samples);
    let pr = pearson_r(&golden, &res.samples);
    eprintln!("vulkan offline B1: max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}");
    assert!(
        mad < 0.05 && snr >= 20.0 && pr >= 0.98,
        "vulkan B1 failed: max_abs_diff={mad} snr_db={snr} pearson_r={pr}"
    );
    Ok(())
}

#[test]
#[ignore = "requires models, golden fixtures and a Vulkan device"]
fn offline_hybrid_golden_b1() -> Result<()> {
    let p = Params::from_file(&fixtures_dir().join("params.json"))?;
    let model = model_dir();
    if !model.join("linxi.onnx").is_file()
        || !share_dir().join("rmvpe.onnx").is_file()
        || !share_dir().join("vec-768-layer-12.onnx").is_file()
    {
        eprintln!("skip: models missing");
        return Ok(());
    }
    let vk = match VulkanBackend::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            return Ok(());
        }
    };
    let (sr, input) = wav::read_wav(&fixtures_dir().join("test_input.wav"))?;
    let (_, golden) = wav::read_wav(&fixtures_dir().join("linxi_onnx_test.wav"))?;
    let pipe = OfflinePipeline::load(&model, &share_dir(), &fixtures_dir(), p)?;
    let cpu = CpuBackend;
    let backends = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &vk,
    };
    let t = std::time::Instant::now();
    let res = pipe.convert(&backends, sr, &input)?;
    eprintln!(
        "hybrid convert {:.1}ms rtf={:.3}",
        t.elapsed().as_secs_f64() * 1000.0,
        res.metrics.rtf
    );
    let mad = max_abs_diff(&golden, &res.samples);
    let snr = snr_db(&golden, &res.samples);
    let pr = pearson_r(&golden, &res.samples);
    eprintln!("hybrid offline B1: max_abs_diff={mad:.6} snr_db={snr:.2} pearson_r={pr:.6}");
    assert!(
        mad < 0.05 && snr >= 20.0 && pr >= 0.98,
        "hybrid B1 failed: max_abs_diff={mad} snr_db={snr} pearson_r={pr}"
    );
    Ok(())
}
