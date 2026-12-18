//! Device-residency property test: a chain of device nodes must upload its
//! host inputs/weights and download only the graph output, and a second run
//! must reuse the pooled buffers and cached pipelines.
//!
//! Graph built in memory (Conv1d -> LeakyRelu -> Conv1d) so the test needs no
//! model files; parity against the CPU backend locks the numeric contract.

use std::collections::HashMap;

use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_onnx::{
    AttrValue, AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
};
use irvc_vulkan::VulkanBackend;
use irvc_vulkan::vk::VkStats;

fn init_f32(name: &str, dims: Vec<i64>, data: &[f32]) -> TensorProto {
    // Deterministic weights.
    let _ = data;
    let n: usize = dims.iter().map(|&d| d as usize).product();
    let vals: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.37 + 0.11).sin() * 0.2)
        .collect();
    TensorProto {
        name: name.to_string(),
        dims,
        data_type: 1,
        float_data: vals,
        ..Default::default()
    }
}

fn attr(name: &str, value: AttrValue) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        value,
    }
}

fn node(
    name: &str,
    op: &str,
    inputs: &[&str],
    outputs: &[&str],
    attrs: Vec<AttributeProto>,
) -> NodeProto {
    NodeProto {
        name: name.to_string(),
        op_type: op.to_string(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        attributes: attrs,
    }
}

fn conv_node(name: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
    node(
        name,
        "Conv",
        inputs,
        outputs,
        vec![
            attr("pads", AttrValue::Ints(vec![1, 1])),
            attr("strides", AttrValue::Ints(vec![1])),
        ],
    )
}

fn tiny_chain() -> ModelProto {
    let nodes = vec![
        conv_node("conv1", &["x", "w1", "b1"], &["h1"]),
        node(
            "act",
            "LeakyRelu",
            &["h1"],
            &["h2"],
            vec![attr("alpha", AttrValue::Float(0.1))],
        ),
        conv_node("conv2", &["h2", "w2", "b2"], &["y"]),
    ];
    ModelProto {
        ir_version: 7,
        opset: 17,
        graph: GraphProto {
            name: "residency_chain".to_string(),
            nodes,
            initializers: vec![
                init_f32("w1", vec![6, 3, 3], &[]),
                init_f32("b1", vec![6], &[]),
                init_f32("w2", vec![4, 6, 3], &[]),
                init_f32("b2", vec![4], &[]),
            ],
            inputs: vec![ValueInfoProto {
                name: "x".to_string(),
                dims: vec![Some(1), Some(3), Some(32)],
            }],
            outputs: vec![ValueInfoProto {
                name: "y".to_string(),
                dims: vec![Some(1), Some(4), Some(32)],
            }],
        },
    }
}

fn x_tensor() -> Tensor {
    let n = 3 * 32;
    let data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).cos() * 0.25).collect();
    Tensor::new_f32(vec![1, 3, 32], data).unwrap()
}

fn check_chain_parity(w: &[f32], g: &[f32]) {
    assert_eq!(w.len(), g.len(), "output length");
    let mad = w
        .iter()
        .zip(g)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(mad < 1e-4, "vulkan chain vs cpu max_abs_diff {mad}");
}

fn check_first_stats(s1: &VkStats) {
    // conv1, LeakyRelu, conv2 => 2 dispatches: the activation is folded into
    // conv1's output write and its node moves the value without a dispatch.
    // One host feed + 4 initializers uploaded once, only the single graph
    // output downloaded.
    assert_eq!(s1.dispatches, 2, "dispatches: {s1:?}");
    assert_eq!(
        s1.uploads, 5,
        "uploads must be feed + initializers only: {s1:?}"
    );
    assert_eq!(
        s1.downloads, 1,
        "downloads must be graph outputs only: {s1:?}"
    );
    assert_eq!(
        s1.batches, 1,
        "both dispatches record into one batch: {s1:?}"
    );
}

fn check_second_stats(s1: &VkStats, s2: &VkStats) {
    // Second run: weights cached on device (no re-upload), pooled buffers and
    // pipelines reused (no new vkBuffer/vkPipeline creation).
    assert_eq!(s2.uploads, 6, "second run uploads only the feed: {s2:?}");
    assert_eq!(s2.downloads, 2, "second run downloads its output: {s2:?}");
    assert_eq!(
        s2.dispatches, 4,
        "second run dispatches the same 2 nodes again: {s2:?}"
    );
    assert_eq!(
        s2.buffers_created, s1.buffers_created,
        "buffers must be pooled across runs: {s2:?}"
    );
    assert!(
        s2.buffer_reuses > s1.buffer_reuses,
        "pool reuse expected: {s2:?}"
    );
}

#[test]
fn graph_run_keeps_tensors_device_resident() {
    let vk = match VulkanBackend::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            return;
        }
    };
    let model = tiny_chain();
    let cpu = CpuBackend;
    let cpu_graph = Graph::from_model(&model, 7).expect("cpu graph");
    let vk_graph = Graph::from_model(&model, 7).expect("vk graph");
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), x_tensor());

    let want = cpu_graph.run(&feeds, &cpu).expect("cpu run");
    let got = vk_graph.run(&feeds, &vk).expect("vk run");
    let w = want.get("y").unwrap().as_f32().unwrap();
    let g = got.get("y").unwrap().as_f32().unwrap();
    check_chain_parity(w, g);

    let s1 = vk.stats().expect("stats 1");
    check_first_stats(&s1);

    let _ = vk_graph.run(&feeds, &vk).expect("vk rerun");
    let s2 = vk.stats().expect("stats 2");
    check_second_stats(&s1, &s2);
}

#[test]
fn host_only_graph_transfers_only_outputs() {
    // A graph without device ops must not touch the device at all.
    let vk = match VulkanBackend::new() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            return;
        }
    };
    let mut g = tiny_chain();
    g.graph.nodes = vec![node("relu", "Relu", &["x"], &["y"], vec![])];
    g.graph.initializers.clear();
    g.graph.outputs[0].name = "y".to_string();
    let graph = Graph::from_model(&g, 1).expect("graph");
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), x_tensor());
    // Relu is device-capable: one dispatch, one output download.
    let _ = graph.run(&feeds, &vk).expect("run");
    let s = vk.stats().expect("stats");
    assert_eq!(s.dispatches, 1, "single relu dispatch: {s:?}");
    assert_eq!(s.uploads, 1, "feed only: {s:?}");
    assert_eq!(s.downloads, 1, "graph output only: {s:?}");
}
