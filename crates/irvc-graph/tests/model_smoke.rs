//! Smoke tests: load each model graph and run one forward pass on synthetic input.

use std::collections::HashMap;
use std::path::PathBuf;

use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;

fn share_dir() -> PathBuf {
    std::env::var("IRVC_V2_SHARE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../../../deploy/onnx-e2e"))
}

fn model_dir() -> PathBuf {
    std::env::var("IRVC_V2_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("../../../output_model/onnx/linxi"))
}

fn find(name: &str, base: PathBuf) -> Option<PathBuf> {
    let p = base.join(name);
    if p.is_file() {
        return Some(p);
    }
    let up = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(&base)
        .join(name);
    if up.is_file() { Some(up) } else { None }
}

#[test]
fn smoke_contentvec() {
    let Some(path) = find("vec-768-layer-12.onnx", share_dir()) else {
        eprintln!("skip: contentvec model missing");
        return;
    };
    let g = Graph::from_file(&path, 42).expect("load contentvec");
    eprintln!(
        "contentvec nodes={} init={} inputs={:?} outputs={:?}",
        g.nodes.len(),
        g.initializers.len(),
        g.inputs,
        g.outputs
    );
    let n = 1600usize;
    let data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.01).sin() * 0.1).collect();
    let mut feeds = HashMap::new();
    feeds.insert(
        "source".to_string(),
        Tensor::new_f32(vec![1, 1, n], data).unwrap(),
    );
    let t = std::time::Instant::now();
    let out = g.run(&feeds, &CpuBackend).expect("run contentvec");
    let embed = out.get("embed").expect("embed");
    eprintln!(
        "contentvec out shape={:?} in {:.1}ms",
        embed.shape,
        t.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn smoke_rmvpe() {
    let Some(path) = find("rmvpe.onnx", share_dir()) else {
        eprintln!("skip: rmvpe model missing");
        return;
    };
    let g = Graph::from_file(&path, 42).expect("load rmvpe");
    eprintln!(
        "rmvpe nodes={} init={} inputs={:?} outputs={:?}",
        g.nodes.len(),
        g.initializers.len(),
        g.inputs,
        g.outputs
    );
    let frames = 32usize;
    let data: Vec<f32> = (0..128 * frames)
        .map(|i| ((i as f32) * 0.003).sin() * 0.1)
        .collect();
    let mut feeds = HashMap::new();
    feeds.insert(
        "input".to_string(),
        Tensor::new_f32(vec![1, 128, frames], data).unwrap(),
    );
    let t = std::time::Instant::now();
    let out = g.run(&feeds, &CpuBackend).expect("run rmvpe");
    let y = out.get("output").expect("output");
    eprintln!(
        "rmvpe out shape={:?} in {:.1}ms",
        y.shape,
        t.elapsed().as_secs_f64() * 1000.0
    );
}

fn generator_feeds(tlen: usize) -> HashMap<String, Tensor> {
    let phone: Vec<f32> = (0..tlen * 768)
        .map(|i| ((i as f32) * 0.001).sin() * 0.1)
        .collect();
    let rnd: Vec<f32> = (0..192 * tlen)
        .map(|i| ((i as f32) * 0.002).cos() * 0.1)
        .collect();
    let mut feeds = HashMap::new();
    feeds.insert(
        "phone".to_string(),
        Tensor::new_f32(vec![1, tlen, 768], phone).unwrap(),
    );
    feeds.insert(
        "phone_lengths".to_string(),
        Tensor::new_i64(vec![1], vec![tlen as i64]).unwrap(),
    );
    feeds.insert(
        "pitch".to_string(),
        Tensor::new_i64(vec![1, tlen], vec![3; tlen]).unwrap(),
    );
    feeds.insert(
        "pitchf".to_string(),
        Tensor::new_f32(vec![1, tlen], vec![200.0; tlen]).unwrap(),
    );
    feeds.insert("ds".to_string(), Tensor::new_i64(vec![1], vec![0]).unwrap());
    feeds.insert(
        "rnd".to_string(),
        Tensor::new_f32(vec![1, 192, tlen], rnd).unwrap(),
    );
    feeds
}

#[test]
fn smoke_generator() {
    let Some(path) = find("linxi.onnx", model_dir()) else {
        eprintln!("skip: generator model missing");
        return;
    };
    let g = Graph::from_file(&path, 42).expect("load generator");
    eprintln!(
        "generator nodes={} init={} inputs={:?} outputs={:?}",
        g.nodes.len(),
        g.initializers.len(),
        g.inputs,
        g.outputs
    );
    let tlen = 4usize;
    let feeds = generator_feeds(tlen);
    let t = std::time::Instant::now();
    let out = g.run(&feeds, &CpuBackend).expect("run generator");
    let audio = out.get("audio").expect("audio");
    eprintln!(
        "generator out shape={:?} in {:.1}ms",
        audio.shape,
        t.elapsed().as_secs_f64() * 1000.0
    );
}
