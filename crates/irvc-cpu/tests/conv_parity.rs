//! conv1d / conv_transpose1d parity against independent naive references.

mod common;

use common::{ConvCfg, cfg, check_conv_transpose1d, check_conv1d, lcg};
use irvc_backend::{ConvAttr, ConvTransposeAttr};
use irvc_core::Tensor;
use irvc_cpu::conv::{conv, conv_transpose};

fn deconv_case(base: ConvCfg, out_pad: usize) -> ConvCfg {
    ConvCfg { out_pad, ..base }
}

#[test]
fn conv1d_matches_reference() {
    let cases = [
        cfg([4, 6, 3], [1, 1, 1], 1, [37, 1]),
        cfg([8, 8, 3], [2, 0, 1], 1, [64, 1]),
        cfg([6, 6, 11], [1, 5, 1], 1, [40, 2]),
        cfg([4, 4, 5], [1, 6, 3], 1, [33, 1]),
        cfg([1, 5, 10], [5, 0, 1], 1, [63, 1]),
        cfg([8, 12, 4], [3, 2, 2], 4, [29, 1]),
        cfg([3, 3, 1], [1, 0, 1], 1, [17, 1]),
        cfg([16, 24, 3], [1, 1, 1], 1, [200, 1]),
    ];
    for c in cases {
        check_conv1d(c, true);
        check_conv1d(c, false);
    }
}

#[test]
fn conv_transpose1d_matches_reference() {
    let cases = [
        cfg([4, 6, 4], [2, 1, 1], 1, [19, 1]),
        cfg([5, 4, 16], [10, 3, 1], 1, [12, 1]),
        cfg([4, 4, 3], [1, 1, 1], 1, [23, 2]),
        cfg([4, 4, 3], [3, 1, 2], 1, [11, 1]),
        cfg([6, 6, 5], [2, 0, 1], 3, [14, 1]),
        cfg([16, 16, 4], [2, 1, 1], 1, [150, 1]),
    ];
    for c in cases {
        for op in [0usize, 1] {
            if op > 0 && c.stride == 1 {
                continue;
            }
            let cc = deconv_case(c, op);
            check_conv_transpose1d(cc, true);
            check_conv_transpose1d(cc, false);
        }
    }
}

#[test]
fn conv_kernels_are_deterministic() {
    let mut seed = 4242u64;
    let c = cfg([8, 8, 3], [1, 1, 1], 1, [41, 1]);
    let x = lcg(&mut seed, c.cin * c.l_in);
    let w = lcg(&mut seed, c.cout * c.cin * c.k);
    let xt = Tensor::new_f32(vec![1, c.cin, c.l_in], x).unwrap();
    let wt = Tensor::new_f32(vec![c.cout, c.cin, c.k], w).unwrap();
    let attr = ConvAttr::conv1d(c.k, c.stride, c.pad0, c.dil, 1);
    let a = conv(&xt, &wt, None, &attr).unwrap();
    let b = conv(&xt, &wt, None, &attr).unwrap();
    assert_eq!(
        a.as_f32().unwrap(),
        b.as_f32().unwrap(),
        "conv1d must be deterministic"
    );
    let dt = ConvTransposeAttr {
        kernel_shape: vec![c.k],
        strides: vec![c.stride],
        pads: vec![c.pad0, c.pad1],
        dilations: vec![c.dil],
        group: 1,
        output_padding: vec![0],
    };
    let wd = Tensor::new_f32(
        vec![c.cin, c.cout, c.k],
        lcg(&mut seed, c.cin * c.cout * c.k),
    )
    .unwrap();
    let d1 = conv_transpose(&xt, &wd, None, &dt).unwrap();
    let d2 = conv_transpose(&xt, &wd, None, &dt).unwrap();
    assert_eq!(
        d1.as_f32().unwrap(),
        d2.as_f32().unwrap(),
        "conv_transpose1d must be deterministic"
    );
}
