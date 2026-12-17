//! Device data-movement ops must reject invalid plans with explicit errors
//! instead of producing a wrong tensor.

mod common;

use irvc_backend::{DeviceExec, PadSpec, SliceSpec};

use common::{data, vk};

#[test]
fn device_data_ops_reject_invalid_plans() {
    let Some(v) = vk() else { return };
    let x = data(&[2, 3]);
    let d = v.upload(&x).unwrap();
    let perm_err = v.transpose(&d, &[0, 0]).unwrap_err().to_string();
    assert!(perm_err.contains("transpose"), "{perm_err}");
    let rank_err = v.transpose(&d, &[0, 1, 2]).unwrap_err().to_string();
    assert!(rank_err.contains("transpose"), "{rank_err}");
    let idx_err = v.gather(&d, &[5], &[1], 1).unwrap_err().to_string();
    assert!(idx_err.contains("out of range"), "{idx_err}");
    let empty_err = v.gather(&d, &[], &[0], 1).unwrap_err().to_string();
    assert!(empty_err.contains("empty indices"), "{empty_err}");
    let pad_err = v
        .pad(
            &d,
            &PadSpec {
                out_shape: vec![2, 3],
                pads: vec![0, 0],
                fill: 0.0,
            },
        )
        .unwrap_err()
        .to_string();
    assert!(pad_err.contains("pad"), "{pad_err}");
    let slice_err = v
        .slice(
            &d,
            &SliceSpec {
                out_shape: vec![2, 3],
                starts: vec![0],
                steps: vec![1],
            },
        )
        .unwrap_err()
        .to_string();
    assert!(slice_err.contains("slice"), "{slice_err}");
    let concat_err = v.concat(&[], 0).unwrap_err().to_string();
    assert!(concat_err.contains("concat"), "{concat_err}");
    let axis_err = v.concat(&[&d], 2).unwrap_err().to_string();
    assert!(axis_err.contains("axis"), "{axis_err}");
    v.release(d);
}
