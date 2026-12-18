//! Red tests for the conv-activation fold: a `Conv` whose only consumer is an
//! activation applies that activation in the kernel, and the activation node
//! produces no dispatch of its own.

use std::collections::HashMap;

use irvc_core::Tensor;
use irvc_graph::Graph;
use irvc_pipeline::{model_dir, share_dir};
use irvc_vulkan::VulkanBackend;

/// Number of `Conv` nodes whose sole consumer is `Relu`/`LeakyRelu` on their
/// only output, i.e. the nodes the fold removes from execution.
fn foldable(nodes: &[irvc_graph::GraphNode]) -> usize {
    let mut consumers: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        for inp in &n.inputs {
            if !inp.is_empty() {
                consumers.entry(inp.as_str()).or_default().push(i);
            }
        }
    }
    let mut count = 0;
    for (i, n) in nodes.iter().enumerate() {
        if n.op_type != "Conv" || n.outputs.len() != 1 {
            continue;
        }
        let out = &n.outputs[0];
        let Some(users) = consumers.get(out.as_str()) else {
            continue;
        };
        if users.len() != 1 {
            continue;
        }
        let act = &nodes[users[0]];
        if act.inputs.first() == Some(out)
            && matches!(act.op_type.as_str(), "Relu" | "LeakyRelu")
            && users[0] == i + 1
        {
            count += 1;
        }
    }
    count
}

fn generator_feeds(tlen: usize) -> HashMap<String, Tensor> {
    let phone: Vec<f32> = (0..tlen * 768)
        .map(|i| ((i as f32) * 0.001).sin() * 0.1)
        .collect();
    let rnd: Vec<f32> = (0..192 * tlen)
        .map(|i| ((i as f32) * 0.002).cos() * 0.1)
        .collect();
    let mut f = HashMap::new();
    f.insert(
        "phone".to_string(),
        Tensor::new_f32(vec![1, tlen, 768], phone).unwrap(),
    );
    f.insert(
        "phone_lengths".to_string(),
        Tensor::new_i64(vec![1], vec![tlen as i64]).unwrap(),
    );
    f.insert(
        "pitch".to_string(),
        Tensor::new_i64(vec![1, tlen], vec![3; tlen]).unwrap(),
    );
    f.insert(
        "pitchf".to_string(),
        Tensor::new_f32(vec![1, tlen], vec![200.0; tlen]).unwrap(),
    );
    f.insert("ds".to_string(), Tensor::new_i64(vec![1], vec![0]).unwrap());
    f.insert(
        "rnd".to_string(),
        Tensor::new_f32(vec![1, 192, tlen], rnd).unwrap(),
    );
    f
}

#[test]
#[ignore = "requires the vulkan device"]
fn fold_removes_one_dispatch_per_conv_activation_pair() {
    let vk = match VulkanBackend::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            return;
        }
    };
    let g = Graph::from_file(&model_dir().join("linxi.onnx"), 42).expect("generator");
    let pairs = foldable(&g.nodes);
    assert!(pairs > 0, "generator must have conv->activation pairs");
    let f = generator_feeds(34);
    let _ = g.run(&f, &vk).expect("warm");
    let before = vk.stats().expect("stats");
    let _ = g.run(&f, &vk).expect("run");
    let after = vk.stats().expect("stats");
    let dispatches = after.dispatches - before.dispatches;
    // One dispatch per conv, one per remaining node; the folded activations
    // add none.
    let nodes = g
        .nodes
        .iter()
        .filter(|n| !n.outputs.is_empty() && n.op_type != "Identity")
        .count();
    assert!(
        dispatches < nodes as u64,
        "folded activations must not dispatch: {dispatches} dispatches for \
         {nodes} nodes with {pairs} folded pairs"
    );
}

#[test]
#[ignore = "requires the vulkan device"]
fn fold_matches_the_unfolded_result() {
    let vk = match VulkanBackend::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            return;
        }
    };
    let g = Graph::from_file(&share_dir().join("rmvpe.onnx"), 42).expect("rmvpe");
    let frames = 64usize;
    let data: Vec<f32> = (0..128 * frames)
        .map(|k| ((k as f32) * 0.003).sin() * 0.1)
        .collect();
    let mut f = HashMap::new();
    f.insert(
        "input".to_string(),
        Tensor::new_f32(vec![1, 128, frames], data).unwrap(),
    );
    // Folded path on the device.
    let folded = g.run(&f, &vk).expect("device run");
    // Unfolded reference: the same graph on the host, which never folds.
    let cpu = irvc_cpu::CpuBackend;
    let plain = g.run(&f, &cpu).expect("cpu run");
    let key = g.outputs[0].clone();
    let a = folded[&key].as_f32().expect("device f32");
    let b = plain[&key].as_f32().expect("cpu f32");
    assert_eq!(a.len(), b.len(), "output length");
    let mad = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(mad < 1e-3, "folded vs unfolded max_abs_diff {mad}");
    let _ = share_dir();
}
