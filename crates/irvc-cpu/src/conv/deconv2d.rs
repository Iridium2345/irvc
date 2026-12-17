//! CPU kernel for 2-D ConvTranspose.

use irvc_backend::ConvTransposeAttr;
use irvc_core::{Result, Tensor};

use super::{bias_vec, deconv_out_len};
use crate::par::par_rows;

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
    let (sh, sw) = (a.strides[0], a.strides[1]);
    let (pt, pl, pb, pr) = (a.pads[0], a.pads[1], a.pads[2], a.pads[3]);
    let (dh, dw) = (a.dilations[0], a.dilations[1]);
    let op_h = a.output_padding.first().copied().unwrap_or(0);
    let op_w = a.output_padding.get(1).copied().unwrap_or(0);
    let out_h = deconv_out_len(h, (pt, pb, op_h), kh, sh, dh);
    let out_w = deconv_out_len(wd, (pl, pr, op_w), kw, sw, dw);
    let bs = bias_vec(b, cout)?;
    let cin_pg = cin / group;
    let mut y = vec![0.0f32; n * cout * out_h * out_w];
    par_rows(&mut y, out_h * out_w, |idx, y_mat| {
        let ni = idx / cout;
        let co = idx % cout;
        let g = co / cout_g;
        let co_g = co % cout_g;
        if let Some(bs) = bs {
            y_mat.fill(bs[co]);
        }
        for ci_l in 0..cin_pg {
            let ci = g * cin_pg + ci_l;
            let x_ch = &xs[(ni * cin + ci) * h * wd..][..h * wd];
            for ki in 0..kh {
                for kj in 0..kw {
                    let wv = ws[((ci * cout_g + co_g) * kh + ki) * kw + kj];
                    for ih in 0..h {
                        let oh = (ih * sh) as isize + (ki * dh) as isize - pt as isize;
                        if oh < 0 || oh >= out_h as isize {
                            continue;
                        }
                        for iw in 0..wd {
                            let ow = (iw * sw) as isize + (kj * dw) as isize - pl as isize;
                            if ow < 0 || ow >= out_w as isize {
                                continue;
                            }
                            y_mat[oh as usize * out_w + ow as usize] += wv * x_ch[ih * wd + iw];
                        }
                    }
                }
            }
        }
    });
    Tensor::new_f32(vec![n, cout, out_h, out_w], y)
}
