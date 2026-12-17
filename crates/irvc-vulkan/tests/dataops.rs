//! Device data-movement ops against the host reference: every result must be
//! bitwise identical (pure copies, including NaN payloads and -0.0), and a
//! rerun must repeat the same bits.

mod common;

use irvc_backend::{DevTensor, DeviceExec, PadSpec, SliceSpec};
use irvc_core::Tensor;
use irvc_graph::host_ops;
use irvc_vulkan::VulkanBackend;

use common::{bits, data, vk};

/// Run `f` twice on the device and compare both results against `want`
/// bitwise.
fn check(label: &str, want: &Tensor, mut f: impl FnMut() -> Tensor) {
    let got = f();
    assert_eq!(got.shape, want.shape, "{label}: shape mismatch");
    assert_eq!(bits(&got), bits(want), "{label}: not bitwise identical");
    let again = f();
    assert_eq!(bits(&again), bits(want), "{label}: rerun differs");
}

fn roundtrip(v: &VulkanBackend, x: &Tensor, f: impl FnOnce(&DevTensor) -> DevTensor) -> Tensor {
    let d = v.upload(x).expect("upload");
    let out = f(&d);
    let t = v.download(&out).expect("download");
    v.release(out);
    v.release(d);
    t
}

#[test]
fn pad_device_matches_host() {
    let Some(v) = vk() else { return };
    let cases: Vec<(Vec<usize>, Vec<i64>, f32)> = vec![
        (vec![2, 3, 4], vec![0, 1, 0, 0, 0, 2], 0.25),
        (vec![2, 3, 4], vec![0; 6], 0.0),
        (vec![2, 3, 4], vec![0, -1, 0, 0, 1, -1], -1.5),
        (vec![7], vec![2, 3], 1.0),
        (vec![4, 6], vec![1, 0, 1, 1], 0.0),
    ];
    for (shape, pads, fill) in cases {
        let x = data(&shape);
        let want = host_ops::pad(&x, &pads, "constant", fill).unwrap();
        // The host reference defines the padded shape; the device op is given it.
        let spec = PadSpec {
            out_shape: want.shape.clone(),
            pads: pads.clone(),
            fill,
        };
        check(&format!("pad {shape:?} pads={pads:?}"), &want, || {
            roundtrip(&v, &x, |d| v.pad(d, &spec).expect("pad op"))
        });
    }
}

/// ONNX arguments for the host reference plus the resolved device plan.
struct SliceCase {
    args: (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>),
    spec: SliceSpec,
}

#[test]
fn slice_device_matches_host() {
    let Some(v) = vk() else { return };
    let x = data(&[3, 4, 5]);
    let cases = [
        SliceCase {
            args: (vec![1], vec![3], vec![0], vec![1]),
            spec: SliceSpec {
                out_shape: vec![2, 4, 5],
                starts: vec![1, 0, 0],
                steps: vec![1, 1, 1],
            },
        },
        SliceCase {
            args: (
                vec![-2, 1, -1],
                vec![1000, 3, -6],
                vec![0, 1, 2],
                vec![1, 2, -1],
            ),
            spec: SliceSpec {
                out_shape: vec![2, 1, 5],
                starts: vec![1, 1, 4],
                steps: vec![1, 2, -1],
            },
        },
        SliceCase {
            args: (vec![0, 0], vec![3, 4], vec![0, 1], vec![1, 2]),
            spec: SliceSpec {
                out_shape: vec![3, 2, 5],
                starts: vec![0, 0, 0],
                steps: vec![1, 2, 1],
            },
        },
        SliceCase {
            args: (vec![1, 2], vec![10, 0], vec![2, 1], vec![2, -1]),
            spec: SliceSpec {
                out_shape: vec![3, 2, 2],
                starts: vec![0, 2, 1],
                steps: vec![1, -1, 2],
            },
        },
    ];
    for (i, case) in cases.iter().enumerate() {
        let (starts, ends, axes, steps) = &case.args;
        let want = host_ops::slice(&x, starts, ends, axes, steps).unwrap();
        check(&format!("slice case {i}"), &want, || {
            roundtrip(&v, &x, |d| v.slice(d, &case.spec).expect("slice op"))
        });
    }
}

#[test]
fn transpose_device_matches_host() {
    let Some(v) = vk() else { return };
    for (shape, perm) in [
        (vec![2, 3, 4], vec![0, 2, 1]),
        (vec![2, 3, 4], vec![2, 0, 1]),
        (vec![5, 6], vec![1, 0]),
        (vec![2, 3, 4, 5], vec![0, 2, 1, 3]),
        (vec![4, 2, 3], vec![0, 1, 2]),
    ] {
        let x = data(&shape);
        let perm_i64: Vec<i64> = perm.iter().map(|&p| p as i64).collect();
        let want = host_ops::transpose(&x, Some(&perm_i64)).unwrap();
        check(&format!("transpose {shape:?} {perm:?}"), &want, || {
            roundtrip(&v, &x, |d| v.transpose(d, &perm).expect("transpose op"))
        });
    }
    let x = data(&[2, 3, 4]);
    let want = host_ops::transpose(&x, None).unwrap();
    check("transpose default", &want, || {
        roundtrip(&v, &x, |d| {
            v.transpose(d, &[2, 1, 0]).expect("transpose op")
        })
    });
}

#[test]
fn concat_device_matches_host() {
    let Some(v) = vk() else { return };
    for (axis, shapes) in [
        (0usize, vec![vec![2, 3], vec![4, 3], vec![1, 3]]),
        (1usize, vec![vec![2, 3, 4], vec![2, 2, 4]]),
        (2usize, vec![vec![2, 3, 4], vec![2, 3, 1], vec![2, 3, 3]]),
    ] {
        let ts: Vec<Tensor> = shapes.iter().map(|s| data(s)).collect();
        let refs: Vec<&Tensor> = ts.iter().collect();
        let want = host_ops::concat(&refs, axis as i64).unwrap();
        check(&format!("concat axis {axis}"), &want, || {
            let devs: Vec<_> = ts.iter().map(|t| v.upload(t).expect("upload")).collect();
            let borrowed: Vec<&DevTensor> = devs.iter().collect();
            let out = v.concat(&borrowed, axis).expect("concat op");
            let t = v.download(&out).expect("download");
            v.release(out);
            for d in devs {
                v.release(d);
            }
            t
        });
    }
}

#[test]
fn gather_device_matches_host() {
    let Some(v) = vk() else { return };
    let x = data(&[3, 4, 5]);
    let cases: Vec<(usize, Vec<usize>, Vec<i64>)> = vec![
        (0, vec![2], vec![2, 0]),
        (1, vec![2], vec![3, -1]),
        (1, vec![2, 2], vec![0, 3, -1, 1]),
        (2, vec![], vec![4]),
        (2, vec![3], vec![0, 4, 2]),
    ];
    for (axis, idx_shape, idx) in cases {
        let indices = Tensor::new_i64(idx_shape.clone(), idx.clone()).unwrap();
        let want = host_ops::gather(&x, &indices, axis as i64).unwrap();
        check(&format!("gather axis {axis} idx {idx:?}"), &want, || {
            roundtrip(&v, &x, |d| {
                v.gather(d, &idx, &idx_shape, axis).expect("gather op")
            })
        });
    }
}
