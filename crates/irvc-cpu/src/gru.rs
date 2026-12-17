//! CPU kernel for ONNX GRU (forward/reverse/bidirectional, layout 0/1,
//! linear_before_reset).
//!
//! The input projection `X W^T + b_W` is one dense product on the shared
//! micro-tile kernel; the time recurrence multiplies `R` with the hidden
//! state through the row-major GEMV in [`crate::simd::gemv`].

mod step;

use irvc_backend::{GruAttr, GruOutput};
use irvc_core::{Error, Result, Tensor};

use crate::gemm::{Product, dense_product};
use step::{DirWeights, GruState, gru_step};

/// Validated GRU geometry; `rows = seq * batch` is the projection height.
struct Input {
    seq: usize,
    batch: usize,
    input: usize,
    rows: usize,
    layout: usize,
}

/// One direction's weight slices.
struct Dir<'a> {
    w: &'a [f32],
    r: &'a [f32],
    b: &'a [f32],
}

/// Output buffers shared by every direction of one GRU call.
struct Outs<'a> {
    y: &'a mut [f32],
    yh: &'a mut [f32],
}

/// Position of one batch sequence in the recurrence.
struct Walk {
    dir: usize,
    bi: usize,
    reverse: bool,
}

/// Executor of both GRU phases for every direction.
struct Plan<'a> {
    geo: Input,
    h: usize,
    lbr: bool,
    dirs: usize,
    src: &'a [f32],
}

/// Validate attributes and weight shapes, returning the geometry and directions.
fn check_shapes(
    x: &Tensor,
    w: &Tensor,
    r: &Tensor,
    b: &Tensor,
    attr: &GruAttr,
) -> Result<(Input, usize)> {
    let h = attr.hidden_size;
    let bidir = attr.direction == "bidirectional";
    let reverse = attr.direction == "reverse";
    if attr.direction != "forward" && !bidir && !reverse {
        return Err(Error::params(format!(
            "unknown GRU direction {}",
            attr.direction
        )));
    }
    if x.rank() < 3 {
        return Err(Error::shape(format!("GRU input rank {} < 3", x.rank())));
    }
    let dirs = if bidir { 2 } else { 1 };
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
    let geo = Input {
        seq,
        batch,
        input,
        rows: seq * batch,
        layout,
    };
    Ok((geo, dirs))
}

/// Gather layout-1 (`[batch, seq, input]`) input rows into `(t, batch)` order.
fn permuted_rows(x: &[f32], geo: &Input) -> Option<Vec<f32>> {
    if geo.layout == 0 {
        return None;
    }
    let mut rows = vec![0.0f32; geo.rows * geo.input];
    for t in 0..geo.seq {
        for bi in 0..geo.batch {
            let src = (bi * geo.seq + t) * geo.input;
            let dst = (t * geo.batch + bi) * geo.input;
            rows[dst..dst + geo.input].copy_from_slice(&x[src..src + geo.input]);
        }
    }
    Some(rows)
}

/// Project the input rows through `w` (`[3h, input]`) and add the input bias.
fn project(src: &[f32], w: &[f32], bias: &[f32], geo: &Input) -> Result<Vec<f32>> {
    let n = bias.len() / 2;
    let mut xt = vec![0.0f32; geo.rows * n];
    if geo.input > 0 && n > 0 {
        let p = Product {
            a: &src[..geo.rows * geo.input],
            a_row: geo.input,
            a_k: 1,
            b: w,
            b_row: 1,
            b_col: geo.input,
            m: geo.rows,
            n,
            k: geo.input,
        };
        dense_product(&p, &mut xt)?;
    }
    if n > 0 {
        for row in xt.chunks_mut(n) {
            for (v, bv) in row.iter_mut().zip(&bias[..n]) {
                *v += *bv;
            }
        }
    }
    Ok(xt)
}

impl Plan<'_> {
    fn sequence(&self, xt: &[f32], dw: &DirWeights<'_>, walk: &Walk, outs: &mut Outs<'_>) {
        let (h, seq, batch) = (self.h, self.geo.seq, self.geo.batch);
        let mut st = GruState::new(h);
        for step in 0..seq {
            let t = if walk.reverse { seq - 1 - step } else { step };
            let off = (t * batch + walk.bi) * 3 * h;
            gru_step(&xt[off..off + 3 * h], &mut st, dw, self.lbr);
            let y_off = if self.geo.layout == 0 {
                ((t * self.dirs + walk.dir) * batch + walk.bi) * h
            } else {
                ((walk.bi * seq + t) * self.dirs + walk.dir) * h
            };
            outs.y[y_off..y_off + h].copy_from_slice(&st.h);
        }
        let yh_off = (walk.dir * batch + walk.bi) * h;
        outs.yh[yh_off..yh_off + h].copy_from_slice(&st.h);
    }

    fn run_dir(&self, dir: usize, d: &Dir<'_>, reverse: bool, outs: &mut Outs<'_>) -> Result<()> {
        let xt = project(self.src, d.w, d.b, &self.geo)?;
        let dw = DirWeights {
            r: d.r,
            b: d.b,
            h: self.h,
        };
        for bi in 0..self.geo.batch {
            let walk = Walk { dir, bi, reverse };
            self.sequence(&xt, &dw, &walk, outs);
        }
        Ok(())
    }
}

pub fn gru(x: &Tensor, w: &Tensor, r: &Tensor, b: &Tensor, attr: &GruAttr) -> Result<GruOutput> {
    let xv = x.as_f32()?;
    let wv = w.as_f32()?;
    let rv = r.as_f32()?;
    let bv = b.as_f32()?;
    let (geo, dirs) = check_shapes(x, w, r, b, attr)?;
    let permuted = permuted_rows(xv, &geo);
    let src = permuted.as_deref().unwrap_or(&xv[..geo.rows * geo.input]);
    let plan = Plan {
        h: attr.hidden_size,
        lbr: attr.linear_before_reset,
        dirs,
        src,
        geo,
    };
    let h = attr.hidden_size;
    let mut y = vec![0.0f32; plan.geo.seq * dirs * plan.geo.batch * h];
    let mut yh = vec![0.0f32; dirs * plan.geo.batch * h];
    for dir in 0..dirs {
        let input = plan.geo.input;
        let d = Dir {
            w: &wv[dir * 3 * h * input..][..3 * h * input],
            r: &rv[dir * 3 * h * h..][..3 * h * h],
            b: &bv[dir * 6 * h..][..6 * h],
        };
        let reverse = attr.direction == "reverse" || (dirs == 2 && dir == 1);
        let mut outs = Outs {
            y: &mut y,
            yh: &mut yh,
        };
        plan.run_dir(dir, &d, reverse, &mut outs)?;
    }
    let y_shape = if plan.geo.layout == 0 {
        vec![plan.geo.seq, dirs, plan.geo.batch, h]
    } else {
        vec![plan.geo.batch, plan.geo.seq, dirs, h]
    };
    Ok(GruOutput {
        y: Tensor::new_f32(y_shape, y)?,
        y_h: Tensor::new_f32(vec![dirs, plan.geo.batch, h], yh)?,
    })
}
