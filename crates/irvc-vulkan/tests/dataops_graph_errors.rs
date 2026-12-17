//! Invalid data-movement parameters must fail with the same error text on the
//! Vulkan and CPU backends (the device routes such nodes to the host path).

mod common;

use std::collections::HashMap;

use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_graph::Graph;
use irvc_onnx::{AttrValue, ModelProto};
use irvc_vulkan::VulkanBackend;

use common::{attr, feed, init_i64, ints, model, node, one_feed, one_op, vk};

/// Which backend and graph failed, as a message.
fn run_err(m: &ModelProto, feeds: &HashMap<String, Tensor>, vk: Option<&VulkanBackend>) -> String {
    let cpu = CpuBackend;
    let want = Graph::from_model(m, 5)
        .expect("cpu graph")
        .run(feeds, &cpu)
        .expect_err("cpu must reject");
    let Some(v) = vk else {
        return want.to_string();
    };
    let got = Graph::from_model(m, 5)
        .expect("vk graph")
        .run(feeds, v)
        .expect_err("vulkan must reject");
    assert_eq!(
        got.to_string(),
        want.to_string(),
        "error text differs between backends"
    );
    got.to_string()
}

#[test]
fn transpose_and_slice_errors_match_host() {
    let Some(v) = vk() else { return };
    let bad_perm = one_op(
        &node(
            "t",
            "Transpose",
            &["x"],
            &["y"],
            vec![ints("perm", &[0, 0, 1])],
        ),
        vec![],
        vec![Some(2), Some(3), Some(4)],
    );
    assert!(run_err(&bad_perm, &one_feed("x", &[2, 3, 4]), Some(&v)).contains("transpose"));
    let zero_step = one_op(
        &node("s", "Slice", &["x", "st", "en", "ax", "sp"], &["y"], vec![]),
        vec![
            init_i64("st", vec![1], &[0]),
            init_i64("en", vec![1], &[2]),
            init_i64("ax", vec![1], &[0]),
            init_i64("sp", vec![1], &[0]),
        ],
        vec![Some(2), Some(3)],
    );
    assert!(run_err(&zero_step, &one_feed("x", &[2, 3]), Some(&v)).contains("step 0"));
}

#[test]
fn gather_and_pad_errors_match_host() {
    let Some(v) = vk() else { return };
    let bad_idx = one_op(
        &node("g", "Gather", &["x", "idx"], &["y"], vec![]),
        vec![init_i64("idx", vec![1], &[7])],
        vec![Some(2), Some(3)],
    );
    assert!(run_err(&bad_idx, &one_feed("x", &[2, 3]), Some(&v)).contains("out of range"));
    let reflect = one_op(
        &node(
            "p",
            "Pad",
            &["x"],
            &["y"],
            vec![
                ints("pads", &[0, 1, 0, 1]),
                attr("mode", AttrValue::String(b"reflect".to_vec())),
            ],
        ),
        vec![],
        vec![Some(2), Some(3)],
    );
    assert!(run_err(&reflect, &one_feed("x", &[2, 3]), Some(&v)).contains("Pad mode"));
    let negative = one_op(
        &node(
            "p",
            "Pad",
            &["x"],
            &["y"],
            vec![ints("pads", &[0, -9, 0, 0])],
        ),
        vec![],
        vec![Some(2), Some(3)],
    );
    assert!(run_err(&negative, &one_feed("x", &[2, 3]), Some(&v)).contains("output dim"));
}

#[test]
fn concat_rank_mismatch_error_matches_host() {
    let Some(v) = vk() else { return };
    let m = model(
        vec![node(
            "c",
            "Concat",
            &["x", "z"],
            &["y"],
            vec![attr("axis", AttrValue::Int(1))],
        )],
        vec![],
        &[
            ("x", vec![Some(2), Some(3)]),
            ("z", vec![Some(2), Some(3), Some(1)]),
        ],
        "y",
    );
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), feed(&[2, 3]));
    feeds.insert("z".to_string(), feed(&[2, 3, 1]));
    assert!(run_err(&m, &feeds, Some(&v)).contains("concat: rank mismatch"));
}
