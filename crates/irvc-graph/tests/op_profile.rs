//! Diagnostic op profiler (ignored): prints slowest nodes per model.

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

fn print_top(label: &str, timings: &[irvc_graph::OpTiming]) {
    let total: f64 = timings.iter().map(|t| t.ms).sum();
    eprintln!("== {label}: {total:.1} ms across {} nodes", timings.len());
    let mut by_op: HashMap<&str, (usize, f64)> = HashMap::new();
    for t in timings {
        let e = by_op.entry(t.op_type.as_str()).or_default();
        e.0 += 1;
        e.1 += t.ms;
    }
    let mut agg: Vec<(&str, usize, f64)> =
        by_op.into_iter().map(|(k, (c, ms))| (k, c, ms)).collect();
    agg.sort_by(|a, b| b.2.total_cmp(&a.2));
    for (op, count, ms) in agg {
        eprintln!("  {ms:8.1} ms  {count:4}x  {op}");
    }
    for t in timings.iter().take(15) {
        eprintln!("  {:8.1} ms  {:20} {}", t.ms, t.op_type, t.name);
    }
}

fn profile_contentvec(cpu: &CpuBackend) {
    let cv = Graph::from_file(&share_dir().join("vec-768-layer-12.onnx"), 42).expect("contentvec");
    let n = 16_000usize;
    let data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.01).sin() * 0.1).collect();
    let mut feeds = HashMap::new();
    feeds.insert(
        "source".to_string(),
        Tensor::new_f32(vec![1, 1, n], data).unwrap(),
    );
    let (_, t) = cv.run_profiled(&feeds, cpu).expect("contentvec run");
    print_top("contentvec 1s", &t);
}

fn profile_rmvpe(cpu: &CpuBackend) {
    let rmvpe = Graph::from_file(&share_dir().join("rmvpe.onnx"), 42).expect("rmvpe");
    let r_frames = 64usize;
    let r_in: Vec<f32> = (0..128 * r_frames)
        .map(|k| ((k as f32) * 0.003).sin() * 0.1)
        .collect();
    let mut feeds = HashMap::new();
    feeds.insert(
        "input".to_string(),
        Tensor::new_f32(vec![1, 128, r_frames], r_in).unwrap(),
    );
    let (_, t) = rmvpe.run_profiled(&feeds, cpu).expect("rmvpe run");
    print_top("rmvpe T=64", &t);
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

fn profile_generator(cpu: &CpuBackend) {
    let generator = Graph::from_file(&model_dir().join("linxi.onnx"), 42).expect("generator");
    let feeds = generator_feeds(34);
    let (_, t) = generator.run_profiled(&feeds, cpu).expect("generator run");
    print_top("generator T=34", &t);
}

#[test]
#[ignore = "diagnostic profiling of slow nodes"]
fn profile_models() {
    let cpu = CpuBackend;
    profile_contentvec(&cpu);
    profile_rmvpe(&cpu);
    profile_generator(&cpu);
}
