//! Device-residency property for the data-movement ops: a chain of device
//! nodes that includes Pad, Slice, Transpose, Concat and Gather must upload
//! only its feed, weights and gather indices, download only the graph output,
//! and produce bitwise-identical intermediates to the host chain.

mod common;

use std::collections::HashMap;

use irvc_backend::Backend;
use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_onnx::{AttrValue, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto};
use irvc_vulkan::vk::VkStats;

use common::{attr, feed, init_f32, init_i64, node, vk};

fn conv_node(n: &str, x: &str, o: &str, w: &str, b: &str) -> NodeProto {
    node(
        n,
        "Conv",
        &[x, w, b],
        &[o],
        vec![
            attr("pads", AttrValue::Ints(vec![1, 1])),
            attr("strides", AttrValue::Ints(vec![1])),
        ],
    )
}

fn chain_nodes() -> Vec<NodeProto> {
    vec![
        conv_node("conv1", "x", "h1", "w1", "b1"),
        node(
            "tr1",
            "Transpose",
            &["h1"],
            &["t1"],
            vec![attr("perm", AttrValue::Ints(vec![0, 2, 1]))],
        ),
        node(
            "g1",
            "Gather",
            &["t1", "idx"],
            &["g1"],
            vec![attr("axis", AttrValue::Int(1))],
        ),
        node(
            "s1",
            "Slice",
            &["g1", "starts", "ends", "axes", "steps"],
            &["s1"],
            vec![],
        ),
        node(
            "c1",
            "Concat",
            &["s1", "s1"],
            &["c1"],
            vec![attr("axis", AttrValue::Int(2))],
        ),
        node(
            "p1",
            "Pad",
            &["c1"],
            &["p1"],
            vec![attr("pads", AttrValue::Ints(vec![0, 0, 0, 0, 0, 2]))],
        ),
        node(
            "tr2",
            "Transpose",
            &["p1"],
            &["t2"],
            vec![attr("perm", AttrValue::Ints(vec![0, 2, 1]))],
        ),
        conv_node("conv2", "t2", "y", "w2", "b2"),
    ]
}

fn chain_inits() -> Vec<TensorProto> {
    vec![
        init_f32("w1", vec![6, 3, 3]),
        init_f32("b1", vec![6]),
        init_f32("w2", vec![4, 6, 3]),
        init_f32("b2", vec![4]),
        init_i64("idx", vec![4], &[5, 3, 1, 0]),
        init_i64("starts", vec![3], &[0, 0, 0]),
        init_i64("ends", vec![3], &[1, 32, 2]),
        init_i64("axes", vec![3], &[0, 1, 2]),
        init_i64("steps", vec![3], &[1, 1, 1]),
    ]
}

/// Conv -> Transpose -> Gather -> Slice -> Concat -> Pad -> Transpose -> Conv
fn chain_model() -> ModelProto {
    ModelProto {
        ir_version: 7,
        opset: 17,
        graph: GraphProto {
            name: "data_movement_chain".to_string(),
            nodes: chain_nodes(),
            initializers: chain_inits(),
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

/// Assert the transfer/pooling counters of one chain run.
fn assert_chain_stats(before: &VkStats, after: &VkStats) {
    // 8 nodes; Concat records one block-copy dispatch per input.
    assert_eq!(
        after.dispatches - before.dispatches,
        9,
        "dispatches must cover every node"
    );
    // 1 feed + 4 conv weights/biases + 1 gather index slot.
    assert_eq!(
        after.uploads - before.uploads,
        6,
        "uploads must be feed + weights + gather indices only"
    );
    assert_eq!(
        after.downloads - before.downloads,
        1,
        "downloads must be the graph output only"
    );
    assert_eq!(
        after.batches - before.batches,
        1,
        "the whole chain records into one batch"
    );
}

/// Run `m` with `name` as an extra graph output and return that tensor.
fn intermediate(
    m: &ModelProto,
    feeds: &HashMap<String, Tensor>,
    backend: &dyn Backend,
    name: &str,
) -> Tensor {
    let mut probe = m.clone();
    probe.graph.outputs.push(ValueInfoProto {
        name: name.to_string(),
        dims: vec![],
    });
    let out = Graph::from_model(&probe, 9)
        .expect("graph")
        .run(feeds, backend)
        .expect("run");
    out.get(name).expect("intermediate output").clone()
}

#[test]
fn data_movement_chain_stays_device_resident() {
    let Some(vk) = vk() else { return };
    let model = chain_model();
    let cpu = CpuBackend;
    let cpu_graph = Graph::from_model(&model, 9).expect("cpu graph");
    let vk_graph = Graph::from_model(&model, 9).expect("vk graph");
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), feed(&[1, 3, 32]));

    let want = cpu_graph.run(&feeds, &cpu).expect("cpu run");
    let before = vk.stats().expect("stats before");
    let got = vk_graph.run(&feeds, &vk).expect("vk run");
    let after = vk.stats().expect("stats after");

    let w = want.get("y").unwrap().as_f32().unwrap();
    let g = got.get("y").unwrap().as_f32().unwrap();
    assert_eq!(w.len(), g.len(), "output length");
    let mad = w
        .iter()
        .zip(g)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(mad < 1e-4, "chain vs cpu max_abs_diff {mad}");
    assert_chain_stats(&before, &after);
    // Data movement does no arithmetic: every intermediate must match host.
    for name in ["s1", "c1", "p1", "t2"] {
        let hc = intermediate(&model, &feeds, &cpu, name);
        let vc = intermediate(&model, &feeds, &vk, name);
        let hb: Vec<u32> = hc.as_f32().unwrap().iter().map(|v| v.to_bits()).collect();
        let vb: Vec<u32> = vc.as_f32().unwrap().iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            hb, vb,
            "{name}: device data movement must be bitwise identical to host"
        );
    }
}
