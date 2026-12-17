//! CPU conv1d kernel built on the shared micro-tile kernel.
//!
//! Output columns split into full-width interior blocks, which read the input
//! window in place (overlapping rows for stride 1, a stride-2 load window for
//! stride 2), and edge panels collected per (batch, group) so the remaining
//! columns are packed once instead of once per output row.

use std::sync::atomic::{AtomicBool, Ordering};

use irvc_backend::ConvAttr;
use irvc_core::{Error, Result, Tensor};

use super::{bias_vec, conv1d_attr, out_len};
use crate::kernels::{TileJob, tier, tile};
use crate::par::{par_rows, task_rows};

/// Geometry of one (batch, group) slice.
struct Geom {
    cin_g: usize,
    l_in: usize,
    l_out: usize,
    k: usize,
    stride: usize,
    pad0: usize,
    dil: usize,
}

/// Column split: `count` interior blocks starting at `start`, plus the edge
/// column ranges `(l0, cols)` the blocks do not cover.
struct Split {
    start: usize,
    count: usize,
    ranges: Vec<(usize, usize)>,
}

/// Edge panel covering output columns `[l0, l0 + cols)`.
struct Panel {
    l0: usize,
    cols: usize,
    data: Vec<f32>,
}

pub(super) fn conv1d(x: &Tensor, w: &Tensor, b: Option<&Tensor>, a: &ConvAttr) -> Result<Tensor> {
    let (n, cin, l_in) = (x.shape[0], x.shape[1], x.shape[2]);
    let (cout, cin_g, k) = (w.shape[0], w.shape[1], w.shape[2]);
    let group = a.group.max(1);
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    if cin != cin_g * group || cout % group != 0 {
        return Err(Error::shape(format!(
            "conv1d channel mismatch: cin={cin} w={cin_g} group={group} cout={cout}"
        )));
    }
    let (stride, pad0, pad1, dil) = conv1d_attr(a)?;
    let l_out = out_len(l_in, (pad0, pad1), k, stride, dil);
    let bs = bias_vec(b, cout)?;
    let co_pg = cout / group;
    let mut y = vec![0.0f32; n * cout * l_out];
    if l_out == 0 || cout == 0 || cin_g == 0 || k == 0 {
        return Tensor::new_f32(vec![n, cout, l_out], y);
    }
    let geom = Geom {
        cin_g,
        l_in,
        l_out,
        k,
        stride,
        pad0,
        dil,
    };
    for ni in 0..n {
        for g in 0..group {
            let x_off = (ni * cin + g * cin_g) * l_in;
            let w_off = g * co_pg * cin_g * k;
            let y_off = (ni * cout + g * co_pg) * l_out;
            let bias_slice = bs.map(|s| &s[g * co_pg..(g + 1) * co_pg]);
            conv1d_group(
                &mut y[y_off..y_off + co_pg * l_out],
                &xs[x_off..x_off + cin_g * l_in],
                &ws[w_off..w_off + co_pg * cin_g * k],
                bias_slice,
                &geom,
            )?;
        }
    }
    Tensor::new_f32(vec![n, cout, l_out], y)
}

fn split_columns(g: &Geom, nr: usize) -> Split {
    // The stride-2 vector path reads one element past its last column.
    let over = usize::from(g.stride == 2);
    let lo = g.pad0.div_ceil(g.stride).min(g.l_out);
    let span = (g.k - 1) * g.dil;
    let hi = if g.l_in + g.pad0 >= span + over {
        ((g.l_in + g.pad0 - span - over - 1) / g.stride + 1).min(g.l_out)
    } else {
        0
    };
    let hi = hi.max(lo);
    let count = (hi - lo) / nr;
    let end = lo + count * nr;
    let mut ranges = Vec::new();
    if lo > 0 {
        ranges.push((0, lo));
    }
    if end < g.l_out {
        ranges.push((end, g.l_out - end));
    }
    Split {
        start: lo,
        count,
        ranges,
    }
}

/// Pack `cin_g * k` im2col rows for output columns `[l0, l0 + cols)`.
fn build_panel(x: &[f32], g: &Geom, l0: usize, cols: usize) -> Vec<f32> {
    let mut p = vec![0.0f32; g.cin_g * g.k * cols];
    par_rows(&mut p, cols, |row, dst| {
        let ci = row / g.k;
        let t = row % g.k;
        let xrow = &x[ci * g.l_in..ci * g.l_in + g.l_in];
        for (e, out) in dst.iter_mut().enumerate() {
            let idx =
                (l0 + e) as isize * g.stride as isize + (t * g.dil) as isize - g.pad0 as isize;
            if idx >= 0 && (idx as usize) < g.l_in {
                *out = xrow[idx as usize];
            }
        }
    });
    p
}

/// Shared operands of one (batch, group) conv1d call.
struct Run<'a> {
    x: &'a [f32],
    w: &'a [f32],
    panels: &'a [Panel],
    g: &'a Geom,
    nr: usize,
}

/// Run the interior blocks of one output row block `(row offset, rows)`.
fn run_interior(run: &Run<'_>, chunk: &mut [f32], block: (usize, usize)) -> bool {
    let g = run.g;
    let (r, mr) = block;
    for bi in 0..split_columns(g, run.nr).count {
        let l0 = split_columns(g, run.nr).start + bi * run.nr;
        let job = TileJob {
            mr,
            nr: run.nr,
            groups: g.cin_g,
            taps: g.k,
            a: run.w,
            a_row: g.cin_g * g.k,
            a_g: g.k,
            a_k: 1,
            b: &run.x[l0 * g.stride - g.pad0..],
            b_g: g.l_in,
            b_row: g.dil,
            b_col: g.stride,
        };
        if tile(&job, &mut chunk[r * g.l_out + l0..], g.l_out, 1.0).is_err() {
            return false;
        }
    }
    true
}

/// Run every edge panel of one output row block `(row offset, rows)`.
fn run_panels(run: &Run<'_>, chunk: &mut [f32], block: (usize, usize)) -> bool {
    let g = run.g;
    let (r, mr) = block;
    for p in run.panels {
        let mut e0 = 0;
        while e0 < p.cols {
            let nr_act = (p.cols - e0).min(run.nr);
            let job = TileJob {
                mr,
                nr: nr_act,
                groups: g.cin_g,
                taps: g.k,
                a: run.w,
                a_row: g.cin_g * g.k,
                a_g: g.k,
                a_k: 1,
                b: &p.data[e0..],
                b_g: g.k * p.cols,
                b_row: p.cols,
                b_col: 1,
            };
            let c = &mut chunk[r * g.l_out + p.l0 + e0..];
            if tile(&job, c, g.l_out, 1.0).is_err() {
                return false;
            }
            e0 += nr_act;
        }
    }
    true
}

/// Fill one output row block: interior blocks first, then the edge panels.
fn run_row_block(run: &Run<'_>, chunk: &mut [f32], block: (usize, usize)) -> bool {
    run_interior(run, chunk, block) && run_panels(run, chunk, block)
}

fn conv1d_group(y: &mut [f32], x: &[f32], w: &[f32], bias: Option<&[f32]>, g: &Geom) -> Result<()> {
    let t = tier();
    let (mr, nr) = (t.mr, t.nr);
    let co = y.len() / g.l_out;
    let panels: Vec<Panel> = split_columns(g, nr)
        .ranges
        .iter()
        .map(|&(l0, cols)| Panel {
            l0,
            cols,
            data: build_panel(x, g, l0, cols),
        })
        .collect();
    let rows_per_task = task_rows(co, mr);
    let failed = AtomicBool::new(false);
    par_rows(y, rows_per_task * g.l_out, |task, chunk| {
        let co0 = task * rows_per_task;
        let rows = chunk.len() / g.l_out;
        for r in 0..rows {
            let v = bias.map(|b| b[co0 + r]).unwrap_or(0.0);
            chunk[r * g.l_out..(r + 1) * g.l_out].fill(v);
        }
        let mut r = 0;
        while r < rows {
            let mr_act = (rows - r).min(mr);
            let run = Run {
                x,
                w: &w[(co0 + r) * g.cin_g * g.k..],
                panels: &panels,
                g,
                nr,
            };
            if !run_row_block(&run, chunk, (r, mr_act)) {
                failed.store(true, Ordering::Relaxed);
            }
            r += mr_act;
        }
    });
    if failed.load(Ordering::Relaxed) {
        return Err(Error::shape("conv1d tile out of bounds"));
    }
    Ok(())
}
