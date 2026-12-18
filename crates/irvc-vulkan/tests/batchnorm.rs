//! Graph-level BatchNormalization routing: device path must match host bitwise.

mod common;

use std::collections::HashMap;

use irvc_core::Tensor;
use irvc_onnx::TensorProto;

use common::{attr, check, feed, init_f32, model, node};

fn init_vec(name: &str, vals: &[f32]) -> TensorProto {
    TensorProto {
        name: name.to_string(),
        dims: vec![vals.len() as i64],
        data_type: 1,
        float_data: vals.to_vec(),
        ..Default::default()
    }
}

fn bn_model(shape: &[i64], c: usize) -> irvc_onnx::ModelProto {
    let var: Vec<f32> = (0..c).map(|i| 0.5 + 0.25 * (i as f32 + 1.0)).collect();
    model(
        vec![node(
            "bn",
            "BatchNormalization",
            &["x", "scale", "bias", "mean", "var"],
            &["y"],
            vec![attr("epsilon", irvc_onnx::AttrValue::Float(1e-5))],
        )],
        vec![
            init_f32("scale", vec![c as i64]),
            init_f32("bias", vec![c as i64]),
            init_f32("mean", vec![c as i64]),
            init_vec("var", &var),
        ],
        &[("x", shape.iter().map(|&d| Some(d)).collect())],
        "y",
    )
}

#[test]
fn batch_norm_runs_on_device_bitwise_equal() {
    // rank-4 NCHW as in the RMVPE decoder.
    let feeds = {
        let mut f = HashMap::new();
        f.insert("x".to_string(), feed(&[1, 8, 3, 5]));
        f
    };
    let m = bn_model(&[1, 8, 3, 5], 8);
    let y = check("batch_norm rank4", &m, &feeds, 2);
    assert_eq!(y.shape, vec![1, 8, 3, 5]);
    // rank-3 NCT path too.
    let feeds3 = {
        let mut f = HashMap::new();
        f.insert("x".to_string(), feed(&[2, 4, 7]));
        f
    };
    let m3 = bn_model(&[2, 4, 7], 4);
    let y3 = check("batch_norm rank3", &m3, &feeds3, 2);
    assert_eq!(y3.shape, vec![2, 4, 7]);
    let _: &Tensor = &y;
}
