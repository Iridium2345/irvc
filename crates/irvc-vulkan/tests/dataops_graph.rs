//! Graph-level parity and device routing for Pad, Slice and Transpose.
//!
//! Every op must produce bitwise identical results on the Vulkan backend and on
//! the CPU backend (pure data movement does no arithmetic) and must run as a
//! device dispatch rather than on the host.

mod common;

use std::collections::HashMap;

use irvc_core::Tensor;
use irvc_onnx::AttrValue;

use common::{attr, bits, check, init_i64, ints, node, one_feed, one_op};

fn pad_case(x: &Tensor, pads: &[i64], attrs: Vec<irvc_onnx::AttributeProto>) -> (Tensor, Vec<i64>) {
    let m = one_op(
        &node("pad", "Pad", &["x"], &["y"], attrs),
        vec![],
        vec![
            Some(x.shape[0] as i64),
            Some(x.shape[1] as i64),
            Some(x.shape[2] as i64),
        ],
    );
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), x.clone());
    let label = format!("pad pads={pads:?}");
    (check(&label, &m, &feeds, 1), pads.to_vec())
}

#[test]
fn pad_matches_host_bitwise() {
    let x = Tensor::new_f32(vec![2, 3, 4], {
        let mut v = common::feed(&[2, 3, 4]).as_f32().unwrap().to_vec();
        v[1] = f32::from_bits(0xffc0_1234);
        v[2] = -0.0;
        v
    })
    .unwrap();
    // Asymmetric pads: +1 on dim 1 top, +2 on dim 2 tail, with a fill value.
    let (y, _) = pad_case(
        &x,
        &[0, 1, 0, 0, 0, 2],
        vec![
            ints("pads", &[0, 1, 0, 0, 0, 2]),
            attr("value", AttrValue::Float(0.25)),
        ],
    );
    assert_eq!(y.shape, vec![2, 4, 6]);
    // Zero pads are a plain copy; NaN/negative-zero bit patterns must survive.
    let (y0, _) = pad_case(&x, &[0; 6], vec![ints("pads", &[0; 6])]);
    assert_eq!(y0.shape, vec![2, 3, 4]);
    assert_eq!(bits(&y0), bits(&x));
    // Negative pads crop.
    let (yc, _) = pad_case(
        &x,
        &[0, -1, 0, 0, 1, -1],
        vec![ints("pads", &[0, -1, 0, 0, 1, -1])],
    );
    assert_eq!(yc.shape, vec![2, 3, 3]);
}

#[test]
fn slice_matches_host_bitwise() {
    let feeds = one_feed("x", &[3, 4, 5]);
    let m = one_op(
        &node(
            "sl",
            "Slice",
            &["x", "starts", "ends", "axes", "steps"],
            &["y"],
            vec![],
        ),
        vec![
            init_i64("starts", vec![3], &[-2, 1, -1]),
            init_i64("ends", vec![3], &[1000, 3, -6]),
            init_i64("axes", vec![3], &[0, 1, 2]),
            init_i64("steps", vec![3], &[1, 2, -1]),
        ],
        vec![Some(3), Some(4), Some(5)],
    );
    let y = check("slice steps", &m, &feeds, 1);
    assert_eq!(y.shape, vec![2, 1, 5]);
    // Axes subset, defaults for axes/steps (attributes absent).
    let m2 = one_op(
        &node("sl2", "Slice", &["x", "s", "e"], &["y"], vec![]),
        vec![
            init_i64("s", vec![2], &[1, -2]),
            init_i64("e", vec![2], &[10, 100]),
        ],
        vec![Some(3), Some(4), Some(5)],
    );
    let y2 = check("slice axes default", &m2, &feeds, 1);
    assert_eq!(y2.shape, vec![2, 2, 5]);
}

#[test]
fn transpose_matches_host_bitwise() {
    let feeds = one_feed("x", &[2, 3, 4]);
    let m = one_op(
        &node(
            "tr",
            "Transpose",
            &["x"],
            &["y"],
            vec![ints("perm", &[0, 2, 1])],
        ),
        vec![],
        vec![Some(2), Some(3), Some(4)],
    );
    let y = check("transpose perm", &m, &feeds, 1);
    assert_eq!(y.shape, vec![2, 4, 3]);
    let md = one_op(
        &node("trd", "Transpose", &["x"], &["y"], vec![]),
        vec![],
        vec![Some(2), Some(3), Some(4)],
    );
    let yd = check("transpose default", &md, &feeds, 1);
    assert_eq!(yd.shape, vec![4, 3, 2]);
}
