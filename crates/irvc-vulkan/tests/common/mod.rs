//! Shared builders for the Vulkan backend tests: in-memory ONNX models,
//! deterministic tensor feeds and the Vulkan availability guard.
//!
//! Each test binary uses a subset of these helpers, hence the module-level
//! `dead_code` allowance.

#![allow(dead_code)]

use std::collections::HashMap;

use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_onnx::{
    AttrValue, AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
};
use irvc_vulkan::VulkanBackend;

/// Skip guard: returns `None` when no Vulkan device is usable.
pub fn vk() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            None
        }
    }
}

pub fn attr(name: &str, value: AttrValue) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        value,
    }
}

pub fn ints(name: &str, v: &[i64]) -> AttributeProto {
    attr(name, AttrValue::Ints(v.to_vec()))
}

pub fn node(
    name: &str,
    op: &str,
    ins: &[&str],
    outs: &[&str],
    attrs: Vec<AttributeProto>,
) -> NodeProto {
    NodeProto {
        name: name.to_string(),
        op_type: op.to_string(),
        inputs: ins.iter().map(|s| s.to_string()).collect(),
        outputs: outs.iter().map(|s| s.to_string()).collect(),
        attributes: attrs,
    }
}

pub fn init_i64(name: &str, dims: Vec<i64>, vals: &[i64]) -> TensorProto {
    TensorProto {
        name: name.to_string(),
        dims,
        data_type: 7,
        int64_data: vals.to_vec(),
        ..Default::default()
    }
}

/// Deterministic F32 initializer values derived from the element index.
pub fn init_f32(name: &str, dims: Vec<i64>) -> TensorProto {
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

/// Deterministic feed values with distinct bit patterns.
pub fn feed(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.37 + 1.5).sin() * 3.0)
        .collect();
    Tensor::new_f32(shape.to_vec(), data).unwrap()
}

/// Feed values with a NaN payload and a negative zero mixed in.
pub fn data(shape: &[usize]) -> Tensor {
    let mut t = feed(shape);
    let v = t.as_f32_mut().unwrap();
    if v.len() > 2 {
        v[1] = f32::from_bits(0xffc0_1234);
        v[2] = -0.0;
    }
    t
}

pub fn bits(t: &Tensor) -> Vec<u32> {
    t.as_f32().unwrap().iter().map(|v| v.to_bits()).collect()
}

pub fn model(
    nodes: Vec<NodeProto>,
    inits: Vec<TensorProto>,
    inputs: &[(&str, Vec<Option<i64>>)],
    output: &str,
) -> ModelProto {
    ModelProto {
        ir_version: 7,
        opset: 17,
        graph: GraphProto {
            name: "test_graph".to_string(),
            nodes,
            initializers: inits,
            inputs: inputs
                .iter()
                .map(|(name, dims)| ValueInfoProto {
                    name: name.to_string(),
                    dims: dims.clone(),
                })
                .collect(),
            outputs: vec![ValueInfoProto {
                name: output.to_string(),
                dims: vec![],
            }],
        },
    }
}

pub fn one_feed(name: &str, shape: &[usize]) -> HashMap<String, Tensor> {
    let mut feeds = HashMap::new();
    feeds.insert(name.to_string(), feed(shape));
    feeds
}

pub fn one_op(op: &NodeProto, inits: Vec<TensorProto>, dims: Vec<Option<i64>>) -> ModelProto {
    model(
        vec![op.clone()],
        inits,
        &[("x", dims)],
        &op.outputs[0].clone(),
    )
}

/// Run `m` on both backends and require bitwise-equal outputs. On the Vulkan
/// side the run must record exactly `dispatches` device dispatches, one output
/// download and one batch.
pub fn check(
    label: &str,
    m: &ModelProto,
    feeds: &HashMap<String, Tensor>,
    dispatches: u64,
) -> Tensor {
    let Some(v) = vk() else {
        return cpu_only(m, feeds);
    };
    let cpu = CpuBackend;
    let want = Graph::from_model(m, 5)
        .expect("cpu graph")
        .run(feeds, &cpu)
        .unwrap_or_else(|e| panic!("{label}: cpu run failed: {e}"));
    let vk_graph = Graph::from_model(m, 5).expect("vk graph");
    let before = v.stats().expect("stats before");
    let got = vk_graph.run(feeds, &v);
    let after = v.stats().expect("stats after");
    let got = got.unwrap_or_else(|e| panic!("{label}: vk run failed: {e}"));
    assert_eq!(
        after.dispatches - before.dispatches,
        dispatches,
        "{label}: expected {dispatches} device dispatches"
    );
    assert_eq!(
        after.downloads - before.downloads,
        1,
        "{label}: only the graph output is downloaded"
    );
    assert_eq!(
        after.batches - before.batches,
        1,
        "{label}: one batch for the chain"
    );
    let y = want.get("y").expect("cpu output");
    let g = got.get("y").expect("vk output");
    assert_eq!(g.shape, y.shape, "{label}: shape mismatch");
    assert_eq!(bits(g), bits(y), "{label}: output not bitwise identical");
    g.clone()
}

fn cpu_only(m: &ModelProto, feeds: &HashMap<String, Tensor>) -> Tensor {
    let cpu = CpuBackend;
    let out = Graph::from_model(m, 5)
        .expect("cpu graph")
        .run(feeds, &cpu)
        .expect("cpu run");
    out.get("y").expect("cpu output").clone()
}
