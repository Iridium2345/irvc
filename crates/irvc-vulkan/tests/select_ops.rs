//! Graph-level parity of device Equal/Where/CumSum: the device path must
//! match the host path bitwise and keep the whole graph on the device.

mod common;

use std::collections::HashMap;

use common::{attr, check, feed, init_f32, model, node};
use irvc_onnx::{AttrValue, TensorProto};

fn init_scalar(name: &str, v: f32) -> TensorProto {
    TensorProto {
        name: name.to_string(),
        dims: vec![],
        data_type: 1,
        float_data: vec![v],
        ..Default::default()
    }
}

fn init_axis(name: &str, axis: i64) -> TensorProto {
    TensorProto {
        name: name.to_string(),
        dims: vec![1],
        data_type: 7,
        int64_data: vec![axis],
        ..Default::default()
    }
}

#[test]
fn where_equal_mask_on_device() {
    // Equal(x, threshold) -> mask, then Where(mask, hi, x).
    let m = model(
        vec![
            node("eq", "Equal", &["x", "thr"], &["mask"], vec![]),
            node("sel", "Where", &["mask", "hi", "x"], &["y"], vec![]),
        ],
        vec![init_scalar("thr", 0.5), init_scalar("hi", -10000.0)],
        &[("x", vec![Some(2), Some(3), Some(5)])],
        "y",
    );
    let mut f = HashMap::new();
    f.insert("x".to_string(), feed(&[2, 3, 5]));
    // 2 dispatches (compare + select), one download (graph output).
    let y = check("where_equal", &m, &f, 2);
    assert_eq!(y.shape, vec![2, 3, 5]);
}

#[test]
fn cumsum_on_device() {
    let m = model(
        vec![node("cs", "CumSum", &["x", "axis"], &["y"], vec![])],
        vec![init_axis("axis", 1)],
        &[("x", vec![Some(2), Some(4)])],
        "y",
    );
    let mut f = HashMap::new();
    f.insert("x".to_string(), feed(&[2, 4]));
    let y = check("cumsum axis1", &m, &f, 1);
    assert_eq!(y.shape, vec![2, 4]);
}

#[test]
fn cumsum_reverse_exclusive_on_device() {
    let m = model(
        vec![node(
            "cs",
            "CumSum",
            &["x", "axis"],
            &["y"],
            vec![
                attr("reverse", AttrValue::Int(1)),
                attr("exclusive", AttrValue::Int(1)),
            ],
        )],
        vec![init_axis("axis", 0)],
        &[("x", vec![Some(3), Some(2)])],
        "y",
    );
    let mut f = HashMap::new();
    f.insert("x".to_string(), feed(&[3, 2]));
    let y = check("cumsum rev excl", &m, &f, 1);
    assert_eq!(y.shape, vec![3, 2]);
    let _ = init_f32;
}
