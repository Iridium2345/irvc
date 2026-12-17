//! CPU kernel for ONNX GRU (forward/reverse/bidirectional, linear_before_reset).

use irvc_backend::{GruAttr, GruOutput};
use irvc_core::{Error, Result, Tensor};

use crate::math;

fn get_x(
    x: &[f32],
    layout: usize,
    seq: usize,
    batch: usize,
    input_size: usize,
    t: usize,
    b: usize,
) -> &[f32] {
    let off = if layout == 0 {
        (t * batch + b) * input_size
    } else {
        (b * seq + t) * input_size
    };
    &x[off..off + input_size]
}

struct DirWeights<'a> {
    w: &'a [f32],
    r: &'a [f32],
    b: &'a [f32],
    h: usize,
    input: usize,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn precompute_xt(
    x: &[f32],
    dw: &DirWeights<'_>,
    seq: usize,
    batch: usize,
    layout: usize,
) -> Vec<f32> {
    let h3 = 3 * dw.h;
    let mut xt = vec![0.0f32; seq * batch * h3];
    for t in 0..seq {
        for bi in 0..batch {
            let xv = get_x(x, layout, seq, batch, dw.input, t, bi);
            let base = (t * batch + bi) * h3;
            for row in 0..h3 {
                let wrow = &dw.w[row * dw.input..row * dw.input + dw.input];
                xt[base + row] = dot(wrow, xv) + dw.b[row];
            }
        }
    }
    xt
}

struct GruState {
    h: Vec<f32>,
    rh: Vec<f32>,
    zr: Vec<f32>,
    rh_vec: Vec<f32>,
}

impl GruState {
    fn new(h: usize) -> Self {
        Self {
            h: vec![0.0; h],
            rh: vec![0.0; 3 * h],
            zr: vec![0.0; 2 * h],
            rh_vec: vec![0.0; h],
        }
    }
}

fn gru_step(xrow: &[f32], st: &mut GruState, dw: &DirWeights<'_>, lbr: bool) {
    let h = dw.h;
    for row in 0..3 * h {
        let rrow = &dw.r[row * h..row * h + h];
        let mut acc = dw.b[3 * h + row];
        for (hv, rv) in st.h.iter().zip(rrow.iter()) {
            acc += hv * rv;
        }
        st.rh[row] = acc;
    }
    for j in 0..h {
        st.zr[j] = math::sigmoidf(xrow[j] + st.rh[j]);
        st.zr[h + j] = math::sigmoidf(xrow[h + j] + st.rh[h + j]);
    }
    if !lbr {
        for j in 0..h {
            st.rh_vec[j] = st.zr[h + j] * st.h[j];
        }
    }
    for j in 0..h {
        let hh = if lbr {
            math::tanhf(xrow[2 * h + j] + st.zr[h + j] * st.rh[2 * h + j])
        } else {
            let row = 2 * h + j;
            let rrow = &dw.r[row * h..row * h + h];
            let mut acc = dw.b[5 * h + j];
            for (rv, hw) in st.rh_vec.iter().zip(rrow.iter()) {
                acc += rv * hw;
            }
            math::tanhf(xrow[2 * h + j] + acc)
        };
        let z = st.zr[j];
        st.h[j] = (1.0 - z) * hh + z * st.h[j];
    }
}

pub fn gru(x: &Tensor, w: &Tensor, r: &Tensor, b: &Tensor, attr: &GruAttr) -> Result<GruOutput> {
    let xv = x.as_f32()?;
    let wv = w.as_f32()?;
    let rv = r.as_f32()?;
    let bv = b.as_f32()?;
    let h = attr.hidden_size;
    let bidir = attr.direction == "bidirectional";
    let reverse_only = attr.direction == "reverse";
    let dirs = if bidir { 2 } else { 1 };
    if attr.direction != "forward" && !bidir && !reverse_only {
        return Err(Error::params(format!(
            "unknown GRU direction {}",
            attr.direction
        )));
    }
    let layout = attr.layout;
    let (seq, batch, input) = if layout == 0 {
        (x.shape[0], x.shape[1], x.shape[2])
    } else {
        (x.shape[1], x.shape[0], x.shape[2])
    };
    if w.shape != vec![dirs, 3 * h, input]
        || r.shape != vec![dirs, 3 * h, h]
        || b.shape != vec![dirs, 6 * h]
    {
        return Err(Error::shape(format!(
            "GRU weight shapes {:?} {:?} {:?} mismatch for dirs={dirs} h={h} input={input}",
            w.shape, r.shape, b.shape
        )));
    }
    let mut y = vec![0.0f32; seq * dirs * batch * h];
    let mut yh = vec![0.0f32; dirs * batch * h];
    for dir in 0..dirs {
        let dw = DirWeights {
            w: &wv[dir * 3 * h * input..dir * 3 * h * input + 3 * h * input],
            r: &rv[dir * 3 * h * h..dir * 3 * h * h + 3 * h * h],
            b: &bv[dir * 6 * h..dir * 6 * h + 6 * h],
            h,
            input,
        };
        let reverse = reverse_only || (bidir && dir == 1);
        let xt = precompute_xt(xv, &dw, seq, batch, layout);
        for bi in 0..batch {
            let mut st = GruState::new(h);
            for step in 0..seq {
                let t = if reverse { seq - 1 - step } else { step };
                let xrow = &xt[(t * batch + bi) * 3 * h..(t * batch + bi) * 3 * h + 3 * h];
                gru_step(xrow, &mut st, &dw, attr.linear_before_reset);
                let y_off = if layout == 0 {
                    ((t * dirs + dir) * batch + bi) * h
                } else {
                    ((bi * seq + t) * dirs + dir) * h
                };
                y[y_off..y_off + h].copy_from_slice(&st.h);
            }
            let yh_off = (dir * batch + bi) * h;
            yh[yh_off..yh_off + h].copy_from_slice(&st.h);
        }
    }
    let y_shape = if layout == 0 {
        vec![seq, dirs, batch, h]
    } else {
        vec![batch, seq, dirs, h]
    };
    Ok(GruOutput {
        y: Tensor::new_f32(y_shape, y)?,
        y_h: Tensor::new_f32(vec![dirs, batch, h], yh)?,
    })
}
