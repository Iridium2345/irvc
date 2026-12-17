//! Graph-level parity and device routing for Concat and Gather.

mod common;

use std::collections::HashMap;

use irvc_onnx::AttrValue;

use common::{attr, check, feed, init_i64, model, node, one_feed, one_op};

#[test]
fn concat_matches_host_bitwise() {
    let x = feed(&[2, 3, 4]);
    // (axis, z shape, expected output shape); `x` is always the first input.
    for (axis, shape_z, out) in [
        (0usize, vec![2usize, 3, 4], vec![6, 3, 4]),
        (1usize, vec![2usize, 2, 4], vec![2, 8, 4]),
        (2usize, vec![2usize, 3, 1], vec![2, 3, 9]),
    ] {
        let mut feeds = HashMap::new();
        feeds.insert("x".to_string(), x.clone());
        feeds.insert("z".to_string(), feed(&shape_z));
        let m = model(
            vec![node(
                "cc",
                "Concat",
                &["x", "x", "z"],
                &["y"],
                vec![attr("axis", AttrValue::Int(axis as i64))],
            )],
            vec![],
            &[
                ("x", vec![Some(2), Some(3), Some(4)]),
                ("z", shape_z.iter().map(|&d| Some(d as i64)).collect()),
            ],
            "y",
        );
        // Three inputs => three block-copy dispatches into one output.
        let y = check(&format!("concat axis {axis}"), &m, &feeds, 3);
        assert_eq!(y.shape, out);
    }
}

#[test]
fn gather_matches_host_bitwise() {
    let feeds = one_feed("x", &[3, 4, 5]);
    // Negative and repeated indices along a middle axis.
    let m = one_op(
        &node(
            "ga",
            "Gather",
            &["x", "idx"],
            &["y"],
            vec![attr("axis", AttrValue::Int(1))],
        ),
        vec![init_i64("idx", vec![2], &[3, -1])],
        vec![Some(3), Some(4), Some(5)],
    );
    let y = check("gather axis1", &m, &feeds, 1);
    assert_eq!(y.shape, vec![3, 2, 5]);
    // Scalar index along axis 0.
    let m0 = one_op(
        &node("gb", "Gather", &["x", "idx"], &["y"], vec![]),
        vec![init_i64("idx", vec![], &[2])],
        vec![Some(3), Some(4), Some(5)],
    );
    let y0 = check("gather scalar axis0", &m0, &feeds, 1);
    assert_eq!(y0.shape, vec![4, 5]);
    // 2-D index tensor expanding to inner axes.
    let m2 = one_op(
        &node(
            "gc",
            "Gather",
            &["x", "idx"],
            &["y"],
            vec![attr("axis", AttrValue::Int(-1))],
        ),
        vec![init_i64("idx", vec![2, 2], &[0, 4, -1, 2])],
        vec![Some(3), Some(4), Some(5)],
    );
    let y2 = check("gather axis-1", &m2, &feeds, 1);
    assert_eq!(y2.shape, vec![3, 4, 2, 2]);
}
