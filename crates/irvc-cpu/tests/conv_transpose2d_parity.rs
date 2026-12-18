//! conv_transpose2d parity against an independent naive reference.

mod common;

use common::{assert_close, lcg};
use irvc_backend::ConvTransposeAttr;
use irvc_core::Tensor;
use irvc_cpu::conv::conv_transpose;

struct Cfg2d {
    cin: usize,
    cout_g: usize,
    k: (usize, usize),
    stride: (usize, usize),
    pads: (usize, usize, usize, usize),
    dil: (usize, usize),
    out_pad: (usize, usize),
    hw: (usize, usize),
    group: usize,
}

impl Cfg2d {
    fn out_h(&self) -> usize {
        let (h, wd) = self.hw;
        let _ = wd;
        (h - 1) * self.stride.0 + self.dil.0 * (self.k.0 - 1) + 1 + self.out_pad.0
            - (self.pads.0 + self.pads.2)
    }
    fn out_w(&self) -> usize {
        let (_, wd) = self.hw;
        (wd - 1) * self.stride.1 + self.dil.1 * (self.k.1 - 1) + 1 + self.out_pad.1
            - (self.pads.1 + self.pads.3)
    }
}

fn ref_deconv2d(c: &Cfg2d, x: &[f32], w: &[f32], b: Option<&[f32]>) -> Vec<f32> {
    let (h, wd) = c.hw;
    let cout = c.cout_g * c.group;
    let cin_pg = c.cin / c.group;
    let (oh_n, ow_n) = (c.out_h(), c.out_w());
    let mut y = vec![0.0f32; cout * oh_n * ow_n];
    for co in 0..cout {
        if let Some(bs) = b {
            let row = &mut y[co * oh_n * ow_n..(co + 1) * oh_n * ow_n];
            row.fill(bs[co]);
        }
    }
    let (kh, kw) = c.k;
    for co in 0..cout {
        let g = co / c.cout_g;
        let co_g = co % c.cout_g;
        for ci_l in 0..cin_pg {
            let ci = g * cin_pg + ci_l;
            let x_ch = &x[ci * h * wd..(ci + 1) * h * wd];
            for ki in 0..kh {
                for kj in 0..kw {
                    let wv = w[((ci * c.cout_g + co_g) * kh + ki) * kw + kj];
                    for ih in 0..h {
                        let oh = (ih * c.stride.0 + ki * c.dil.0) as isize - c.pads.0 as isize;
                        if oh < 0 || oh as usize >= oh_n {
                            continue;
                        }
                        for iw in 0..wd {
                            let ow = (iw * c.stride.1 + kj * c.dil.1) as isize - c.pads.1 as isize;
                            if ow < 0 || ow as usize >= ow_n {
                                continue;
                            }
                            y[co * oh_n * ow_n + oh as usize * ow_n + ow as usize] +=
                                wv * x_ch[ih * wd + iw];
                        }
                    }
                }
            }
        }
    }
    y
}

fn check(c: Cfg2d, with_bias: bool, tag: &str) {
    let mut seed = 0x1234_5678_u64 ^ ((c.cin * 31 + c.cout_g * 17 + c.k.0 * 7) as u64);
    let (h, wd) = c.hw;
    let x = lcg(&mut seed, c.cin * h * wd);
    let w = lcg(&mut seed, c.cin * c.cout_g * c.k.0 * c.k.1);
    let cout = c.cout_g * c.group;
    let b: Option<Vec<f32>> = with_bias.then(|| lcg(&mut seed, cout));
    let xt = Tensor::new_f32(vec![1, c.cin, h, wd], x.clone()).unwrap();
    let wt = Tensor::new_f32(vec![c.cin, c.cout_g, c.k.0, c.k.1], w.clone()).unwrap();
    let bt = b
        .as_ref()
        .map(|v| Tensor::new_f32(vec![cout], v.clone()).unwrap());
    let attr = ConvTransposeAttr {
        kernel_shape: vec![c.k.0, c.k.1],
        strides: vec![c.stride.0, c.stride.1],
        pads: vec![c.pads.0, c.pads.1, c.pads.2, c.pads.3],
        dilations: vec![c.dil.0, c.dil.1],
        group: c.group,
        output_padding: vec![c.out_pad.0, c.out_pad.1],
    };
    let got = conv_transpose(&xt, &wt, bt.as_ref(), &attr).unwrap();
    let want = ref_deconv2d(&c, &x, &w, b.as_deref());
    assert_eq!(
        got.shape,
        vec![1, cout, c.out_h(), c.out_w()],
        "{tag}: shape"
    );
    assert_close(tag, got.as_f32().unwrap(), &want);
}

#[test]
fn conv_transpose2d_matches_reference() {
    let base = Cfg2d {
        cin: 4,
        cout_g: 3,
        k: (3, 3),
        stride: (2, 2),
        pads: (1, 1, 1, 1),
        dil: (1, 1),
        out_pad: (1, 1),
        hw: (3, 4),
        group: 1,
    };
    check(base, true, "deconv2d 3x3 s2 p1 op1");
}

#[test]
fn conv_transpose2d_strides_and_dilations() {
    let mut c = Cfg2d {
        cin: 3,
        cout_g: 2,
        k: (3, 2),
        stride: (1, 1),
        pads: (1, 1, 1, 1),
        dil: (1, 1),
        out_pad: (0, 0),
        hw: (4, 3),
        group: 1,
    };
    check(c.clone_cfg(), true, "deconv2d s1");
    c.stride = (2, 3);
    c.pads = (0, 1, 1, 0);
    c.out_pad = (1, 0);
    check(c.clone_cfg(), false, "deconv2d s(2,3) pads uneven");
    c.stride = (1, 1);
    c.dil = (2, 1);
    c.pads = (1, 1, 1, 1);
    c.out_pad = (0, 0);
    check(c.clone_cfg(), true, "deconv2d dil (2,1)");
    c.group = 3;
    c.cin = 6;
    c.cout_g = 2;
    c.dil = (1, 1);
    check(c, true, "deconv2d group 3");
}

impl Cfg2d {
    fn clone_cfg(&self) -> Cfg2d {
        Cfg2d {
            cin: self.cin,
            cout_g: self.cout_g,
            k: self.k,
            stride: self.stride,
            pads: self.pads,
            dil: self.dil,
            out_pad: self.out_pad,
            hw: self.hw,
            group: self.group,
        }
    }
}
