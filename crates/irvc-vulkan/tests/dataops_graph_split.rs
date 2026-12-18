//! Graph-level parity and device routing for `Split`.
//!
//! `Split` must stay on the device (one slice dispatch per output) and match
//! the host path bitwise: sizes from the second input, from the `split`
//! attribute, or an even split.

mod common;

use std::collections::HashMap;

use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_onnx::{AttrValue, ModelProto, ValueInfoProto};

use common::{attr, bits, feed, init_i64, ints, model, node, vk};

fn split_model(attrs: Vec<irvc_onnx::AttributeProto>, sizes: Option<Vec<i64>>) -> ModelProto {
    let ins: Vec<&str> = match sizes {
        Some(_) => vec!["x", "sizes"],
        None => vec!["x"],
    };
    let mut m = model(
        vec![node("sp", "Split", &ins, &["y0", "y1"], attrs)],
        sizes
            .map(|v| vec![init_i64("sizes", vec![2], &v)])
            .unwrap_or_default(),
        &[("x", vec![Some(2), Some(6), Some(4)])],
        "y0",
    );
    m.graph.outputs.push(ValueInfoProto {
        name: "y1".to_string(),
        dims: vec![],
    });
    m
}

fn run_both(label: &str, m: &ModelProto, vk_backend: &irvc_vulkan::VulkanBackend) {
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), feed(&[2, 6, 4]));
    let cpu = CpuBackend;
    let want = Graph::from_model(m, 5)
        .expect("cpu graph")
        .run(&feeds, &cpu)
        .unwrap_or_else(|e| panic!("{label}: cpu run failed: {e}"));
    let before = vk_backend.stats().expect("stats before");
    let got = Graph::from_model(m, 5)
        .expect("vk graph")
        .run(&feeds, vk_backend)
        .unwrap_or_else(|e| panic!("{label}: vk run failed: {e}"));
    let after = vk_backend.stats().expect("stats after");
    // Two outputs => two slice dispatches, both outputs downloaded, one batch.
    assert_eq!(
        after.dispatches - before.dispatches,
        2,
        "{label}: expected two device slice dispatches"
    );
    assert_eq!(after.batches - before.batches, 1, "{label}: one batch");
    for name in ["y0", "y1"] {
        let a = want.get(name).expect("cpu output");
        let b = got.get(name).expect("vk output");
        assert_eq!(b.shape, a.shape, "{label}: {name} shape");
        assert_eq!(bits(b), bits(a), "{label}: {name} not bitwise identical");
    }
}

#[test]
fn split_device_matches_host_bitwise() {
    let Some(v) = vk() else { return };
    let even = split_model(vec![attr("axis", AttrValue::Int(1))], None);
    run_both("split even", &even, &v);
    let attr_sizes = split_model(
        vec![attr("axis", AttrValue::Int(1)), ints("split", &[2, 4])],
        None,
    );
    run_both("split attr", &attr_sizes, &v);
    let input_sizes = split_model(vec![attr("axis", AttrValue::Int(-2))], Some(vec![4, 2]));
    run_both("split sizes input", &input_sizes, &v);
}

#[test]
fn split_attr_preserves_sizes() {
    // A `split` attribute without a second input must not be replaced by an
    // even split: the host path honours the attribute and so must the device.
    let Some(v) = vk() else { return };
    let m = split_model(
        vec![attr("axis", AttrValue::Int(1)), ints("split", &[1, 5])],
        None,
    );
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), feed(&[2, 6, 4]));
    let cpu = CpuBackend;
    let want = Graph::from_model(&m, 5).unwrap().run(&feeds, &cpu).unwrap();
    let got = Graph::from_model(&m, 5).unwrap().run(&feeds, &v).unwrap();
    let y0: &Tensor = want.get("y0").unwrap();
    let y1: &Tensor = want.get("y1").unwrap();
    assert_eq!(y0.shape, vec![2, 1, 4], "host splits 1/5 per attribute");
    assert_eq!(y1.shape, vec![2, 5, 4]);
    assert_eq!(bits(got.get("y0").unwrap()), bits(y0));
    assert_eq!(bits(got.get("y1").unwrap()), bits(y1));
}
