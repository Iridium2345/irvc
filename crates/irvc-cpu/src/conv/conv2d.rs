//! CPU kernel for 2-D Conv.
//!
//! 2-D Conv is an implicit GEMM: the input taps for one output position chunk
//! are packed into a `K x chunk` panel (`K = cin_g * kh * kw`, see
//! [`conv2d_panel`]) and the shared micro-tile kernel multiplies the
//! `[cout_g, K]` weight rows against it. Channel rows of the output stay
//! contiguous, so the parallel split over channel blocks writes disjoint
//! slices of `y`.

use std::sync::atomic::{AtomicBool, Ordering};

use irvc_backend::ConvAttr;
use irvc_core::{Error, Result, Tensor};

use super::conv2d_panel::{Geom, chunk_len, fill_bias, pack_panel};
use super::{bias_vec, out_len};
use crate::kernels::{Tier, TileJob, tier, tile};
use crate::par::{par_rows, task_rows};

/// Packed panel of output positions `p0..p0 + cn` and its destination scale.
struct Chunk<'a> {
    panel: &'a [f32],
    p0: usize,
    cn: usize,
    beta: f32,
}

/// Fill columns `p0..p0 + cn` of the channel rows in `chunk` with `bs`.
fn fill_bias_chunk(chunk: &mut [f32], n_pos: usize, ch: &Chunk<'_>, bs: &[f32]) {
    for (r, bs) in bs.iter().enumerate() {
        chunk[r * n_pos + ch.p0..r * n_pos + ch.p0 + ch.cn].fill(*bs);
    }
}

/// Tile all `(mr, nr)` blocks of the channel rows owned by one task; `false`
/// reports a rejected tile job.
fn tile_rows(g: &Geom<'_>, ch: &Chunk<'_>, chunk: &mut [f32], co0: usize, t: Tier) -> bool {
    let (n_pos, k) = (g.n_pos(), g.k());
    let rows = chunk.len() / n_pos;
    let mut r = 0;
    while r < rows {
        let mr = (rows - r).min(t.mr);
        let mut col = 0;
        while col < ch.cn {
            let nr = (ch.cn - col).min(t.nr);
            let job = TileJob {
                mr,
                nr,
                groups: 1,
                taps: k,
                a: &g.w[(co0 + r) * k..],
                a_row: k,
                a_g: 0,
                a_k: 1,
                b: &ch.panel[col..],
                b_g: 0,
                b_row: ch.cn,
                b_col: 1,
            };
            let c = &mut chunk[r * n_pos + ch.p0 + col..];
            if tile(&job, c, n_pos, ch.beta).is_err() {
                return false;
            }
            col += nr;
        }
        r += mr;
    }
    true
}

/// Accumulate one position chunk `p0..p0 + cn` of `y` from the packed panel.
fn gemm_chunk(g: &Geom<'_>, ch: &Chunk<'_>, y: &mut [f32], bias: Option<&[f32]>) -> Result<()> {
    let n_pos = g.n_pos();
    let t = tier();
    let rows_per = task_rows(g.cout, t.mr);
    let failed = AtomicBool::new(false);
    par_rows(y, rows_per * n_pos, |task, chunk| {
        let co0 = task * rows_per;
        let rows = chunk.len() / n_pos;
        if let Some(bs) = bias {
            fill_bias_chunk(chunk, n_pos, ch, &bs[co0..co0 + rows]);
        }
        if !tile_rows(g, ch, chunk, co0, t) {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.load(Ordering::Relaxed) {
        return Err(Error::shape("conv2d tile out of bounds"));
    }
    Ok(())
}

/// Run one `(batch, group)` slice chunk by chunk.
fn conv2d_slice(
    geom: &Geom<'_>,
    panel: &mut [f32],
    chunk: usize,
    y_group: &mut [f32],
    bias: Option<&[f32]>,
) -> Result<()> {
    let (k, n_pos) = (geom.k(), geom.n_pos());
    if k == 0 {
        fill_bias(y_group, bias, n_pos);
        return Ok(());
    }
    let beta = if bias.is_some() { 1.0 } else { 0.0 };
    let mut p0 = 0;
    while p0 < n_pos {
        let cn = chunk.min(n_pos - p0);
        pack_panel(geom, &mut panel[..k * cn], cn, p0);
        let ch = Chunk {
            panel: &panel[..k * cn],
            p0,
            cn,
            beta,
        };
        gemm_chunk(geom, &ch, y_group, bias)?;
        p0 += cn;
    }
    Ok(())
}

pub(super) fn conv2d(x: &Tensor, w: &Tensor, b: Option<&Tensor>, a: &ConvAttr) -> Result<Tensor> {
    let (n, cin, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (cout, cin_g, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    let group = a.group.max(1);
    let xs = x.as_f32()?;
    let ws = w.as_f32()?;
    if cin != cin_g * group || cout % group != 0 {
        return Err(Error::shape("conv2d channel/group mismatch"));
    }
    let (sh, sw) = (a.strides[0], a.strides[1]);
    let (pt, pl, pb, pr) = (a.pads[0], a.pads[1], a.pads[2], a.pads[3]);
    let (dh, dw) = (a.dilations[0], a.dilations[1]);
    if sh == 0 || sw == 0 || dh == 0 || dw == 0 {
        return Err(Error::shape("conv2d stride and dilation must be >= 1"));
    }
    let out_h = out_len(h, (pt, pb), kh, sh, dh);
    let out_w = out_len(wd, (pl, pr), kw, sw, dw);
    let bs = bias_vec(b, cout)?;
    let (co_pg, k) = (cout / group, cin_g * kh * kw);
    let n_pos = out_h * out_w;
    let chunk = chunk_len(k, n_pos);
    let mut panel = vec![0.0f32; k * chunk];
    let mut y = vec![0.0f32; n * cout * n_pos];
    for ni in 0..n {
        for g in 0..group {
            let geom = Geom {
                x_ch: &xs[(ni * cin + g * cin_g) * h * wd..][..cin_g * h * wd],
                w: &ws[g * co_pg * k..][..co_pg * k],
                cout: co_pg,
                cin_g,
                h,
                wd,
                out_h,
                out_w,
                k2: (kh, kw),
                stride: (sh, sw),
                pad: (pt, pl),
                dil: (dh, dw),
            };
            let y_group = &mut y[(ni * cout + g * co_pg) * n_pos..][..co_pg * n_pos];
            let bias = bs.map(|s| &s[g * co_pg..(g + 1) * co_pg]);
            conv2d_slice(&geom, &mut panel, chunk, y_group, bias)?;
        }
    }
    Tensor::new_f32(vec![n, cout, out_h, out_w], y)
}
