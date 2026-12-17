//! Phase decomposition and tile driver for 1-D transposed convolution.

use std::sync::atomic::{AtomicBool, Ordering};

use irvc_core::{Error, Result};

use crate::kernels::{TileJob, tier, tile};
use crate::par::{par_rows, task_rows};

#[derive(Clone, Copy)]
pub(super) struct Tap {
    ki: usize,
    q: isize,
}

/// Dimensions of one 1-D transposed convolution.
pub(super) struct Dims {
    pub cin_pg: usize,
    pub l_in: usize,
    pub l_out: usize,
    pub k: usize,
    pub stride: usize,
    pub pad0: usize,
    pub dil: usize,
}

pub(super) struct Geom {
    pub cin_pg: usize,
    pub l_out: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub l_pad: usize,
    /// Taps landing on each output phase `r = l mod stride`.
    phases: Vec<Vec<Tap>>,
}

impl Geom {
    pub(super) fn new(d: &Dims) -> Self {
        let mut phases = vec![Vec::new(); d.stride];
        let mut qmax = 0usize;
        for ki in 0..d.k {
            let a = (ki * d.dil) as isize - d.pad0 as isize;
            let r = a.rem_euclid(d.stride as isize) as usize;
            let q = a.div_euclid(d.stride as isize);
            qmax = qmax.max(q.unsigned_abs());
            phases[r].push(Tap { ki, q });
        }
        let pad = qmax + 1;
        let l_pad = d.l_in + 4 * pad + 2 * tier().nr + d.k + 16;
        Self {
            cin_pg: d.cin_pg,
            l_out: d.l_out,
            k: d.k,
            stride: d.stride,
            pad,
            l_pad,
            phases,
        }
    }
}

/// Tile coordinates inside one caller task.
struct Block {
    r: usize,
    co_abs: usize,
    grp: usize,
    co_in: usize,
    mr_act: usize,
    j0: usize,
    jlen: usize,
}

/// Shared tile geometry for one batch run.
pub(super) struct Ctx<'a> {
    pub g: &'a Geom,
    pub mr: usize,
    pub nr: usize,
    pub cout_g: usize,
}

pub(super) fn run_batch(
    y: &mut [f32],
    xpad: &[f32],
    wp: &[f32],
    bias: Option<&[f32]>,
    ctx: &Ctx<'_>,
) -> Result<()> {
    let g = ctx.g;
    let cout = ctx.cout_g * (xpad.len() / (g.cin_pg * g.l_pad));
    let rows_per_task = task_rows(cout, ctx.mr);
    let j_count = g.l_out.div_ceil(g.stride);
    let failed = AtomicBool::new(false);
    par_rows(y, rows_per_task * g.l_out, |task, chunk| {
        let mut tmp = vec![0.0f32; g.stride * ctx.mr * ctx.nr];
        let co0 = task * rows_per_task;
        let rows = chunk.len() / g.l_out;
        let mut r = 0usize;
        while r < rows {
            let co = co0 + r;
            let grp = co / ctx.cout_g;
            let co_in = co % ctx.cout_g;
            let mr_act = (rows - r).min(ctx.mr).min(ctx.cout_g - co_in);
            let mut j0 = 0usize;
            while j0 < j_count {
                let jlen = (j_count - j0).min(ctx.nr);
                let blk = Block {
                    r,
                    co_abs: co,
                    grp,
                    co_in,
                    mr_act,
                    j0,
                    jlen,
                };
                if compute_tiles(&mut tmp, (xpad, wp), &blk, ctx).is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
                write_block(&tmp, chunk, &blk, bias, ctx);
                j0 += jlen;
            }
            r += mr_act;
        }
    });
    if failed.load(Ordering::Relaxed) {
        return Err(Error::shape("deconv1d tile out of bounds"));
    }
    Ok(())
}

fn compute_tiles(tmp: &mut [f32], src: (&[f32], &[f32]), blk: &Block, ctx: &Ctx<'_>) -> Result<()> {
    let (xpad, wp) = src;
    let g = ctx.g;
    let phase_len = ctx.mr * ctx.nr;
    let xg = &xpad[blk.grp * g.cin_pg * g.l_pad..];
    let wg = &wp[blk.grp * g.k * ctx.cout_g * g.cin_pg..];
    for (ph, taps) in g.phases.iter().enumerate() {
        if taps.is_empty() {
            continue;
        }
        let dst = &mut tmp[ph * phase_len..];
        for (ti, tap) in taps.iter().enumerate() {
            let w_off = (tap.ki * ctx.cout_g + blk.co_in) * g.cin_pg;
            let b_off = (blk.j0 as isize + g.pad as isize - tap.q) as usize;
            let job = TileJob {
                mr: blk.mr_act,
                nr: blk.jlen,
                groups: 1,
                taps: g.cin_pg,
                a: &wg[w_off..],
                a_row: g.cin_pg,
                a_g: 0,
                a_k: 1,
                b: &xg[b_off..],
                b_g: 0,
                b_row: g.l_pad,
                b_col: 1,
            };
            let beta = if ti == 0 { 0.0 } else { 1.0 };
            tile(&job, dst, ctx.nr, beta)?;
        }
    }
    Ok(())
}

fn write_block(tmp: &[f32], chunk: &mut [f32], blk: &Block, bias: Option<&[f32]>, ctx: &Ctx<'_>) {
    let g = ctx.g;
    let phase_len = ctx.mr * ctx.nr;
    for rr in 0..blk.mr_act {
        let bval = bias.map(|b| b[blk.co_abs + rr]).unwrap_or(0.0);
        let row = &mut chunk[(blk.r + rr) * g.l_out..];
        for pos in 0..g.stride * blk.jlen {
            let l = blk.j0 * g.stride + pos;
            if l >= g.l_out {
                break;
            }
            let ph = pos % g.stride;
            let j = pos / g.stride;
            row[l] = tmp[ph * phase_len + rr * ctx.nr + j] + bval;
        }
    }
}
