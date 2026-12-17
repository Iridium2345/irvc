//! CPU kernel for 2-D ConvTranspose.

use irvc_backend::ConvTransposeAttr;
use irvc_core::{Result, Tensor};

use super::{bias_vec, deconv_out_len};
use crate::par::par_rows;

struct Kernel<'a> {
    xs: &'a [f32],
    ws: &'a [f32],
    h: usize,
    wd: usize,
    cin: usize,
    cout_g: usize,
    cin_pg: usize,
    out_h: usize,
    out_w: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
    dh: usize,
    dw: usize,
    kh: usize,
    kw: usize,
}

impl Kernel<'_> {
    fn accum(&self, ni: usize, co: usize, y_mat: &mut [f32]) {
        let g = co / self.cout_g;
        let co_g = co % self.cout_g;
        for ci_l in 0..self.cin_pg {
            let ci = g * self.cin_pg + ci_l;
            let x_ch = &self.xs[(ni * self.cin + ci) * self.h * self.wd..][..self.h * self.wd];
            for ki in 0..self.kh {
                for kj in 0..self.kw {
                    let wv = self.ws[((ci * self.cout_g + co_g) * self.kh + ki) * self.kw + kj];
                    for ih in 0..self.h {
                        let oh =
                            (ih * self.sh) as isize + (ki * self.dh) as isize - self.pt as isize;
                        if oh < 0 || oh >= self.out_h as isize {
                            continue;
                        }
                        for iw in 0..self.wd {
                            let ow = (iw * self.sw) as isize + (kj * self.dw) as isize
                                - self.pl as isize;
                            if ow < 0 || ow >= self.out_w as isize {
                                continue;
                            }
                            y_mat[oh as usize * self.out_w + ow as usize] +=
                                wv * x_ch[ih * self.wd + iw];
                        }
                    }
                }
            }
        }
    }
}

fn out_dims(h: usize, wd: usize, kh: usize, kw: usize, a: &ConvTransposeAttr) -> (usize, usize) {
    let (sh, sw) = (a.strides[0], a.strides[1]);
    let (pt, pl, pb, pr) = (a.pads[0], a.pads[1], a.pads[2], a.pads[3]);
    let (dh, dw) = (a.dilations[0], a.dilations[1]);
    let op_h = a.output_padding.first().copied().unwrap_or(0);
    let out_w = deconv_out_len(
        wd,
        (pl, pr, a.output_padding.get(1).copied().unwrap_or(0)),
        kw,
        sw,
        dw,
    );
    let out_h = deconv_out_len(h, (pt, pb, op_h), kh, sh, dh);
    (out_h, out_w)
}

pub(super) fn conv_transpose2d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    a: &ConvTransposeAttr,
) -> Result<Tensor> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (_, cout_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    let group = a.group.max(1);
    let cout = cout_g * group;
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    let (out_h, out_w) = out_dims(h, wd, kh, kw, a);
    let bs = bias_vec(b, cout)?;
    let cin_pg = cin / group;
    let mut y = vec![0.0f32; n * cout * out_h * out_w];
    let kernel = Kernel {
        xs,
        ws,
        h,
        wd,
        cin,
        cout_g,
        cin_pg,
        out_h,
        out_w,
        sh: a.strides[0],
        sw: a.strides[1],
        pt: a.pads[0],
        pl: a.pads[1],
        dh: a.dilations[0],
        dw: a.dilations[1],
        kh,
        kw,
    };
    par_rows(&mut y, out_h * out_w, |idx, y_mat| {
        let ni = idx / cout;
        let co = idx % cout;
        if let Some(bs) = bs {
            y_mat.fill(bs[co]);
        }
        kernel.accum(ni, co, y_mat);
    });
    Tensor::new_f32(vec![n, cout, out_h, out_w], y)
}
