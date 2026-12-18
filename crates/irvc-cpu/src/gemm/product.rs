//! Dense strided product core shared by matmul and gemm.

use std::sync::atomic::{AtomicBool, Ordering};

use irvc_core::{Error, Result};

use crate::kernels::{TileJob, tier, tile};
use crate::par::{par_rows, task_rows};

/// Row-major operands of one strided matrix product: `A[r, kk]` lives at
/// `a[r * a_row + kk * a_k]`, `B[kk, j]` at `b[kk * b_row + j * b_col]` and the
/// output `C[r, j]` at `c[r * n + j]`.
pub(crate) struct Product<'a> {
    pub a: &'a [f32],
    pub a_row: usize,
    pub a_k: usize,
    pub b: &'a [f32],
    pub b_row: usize,
    pub b_col: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

fn check(p: &Product<'_>, out_len: usize) -> Result<()> {
    if p.k == 0 {
        return Err(Error::shape("matmul reduction length is zero"));
    }
    if out_len < p.m * p.n {
        return Err(Error::shape("matmul output too small"));
    }
    Ok(())
}

/// Compute `rows` output rows starting at `r_base` on the calling thread.
/// Column tiles are the outer loop so each block of `B` stays hot across the
/// row blocks that consume it.
fn tile_rows(p: &Product<'_>, out: &mut [f32], r_base: usize, rows: usize) -> bool {
    let t = tier();
    let (mr, nr) = (t.mr, t.nr);
    let mut col = 0;
    while col < p.n {
        let nr_act = (p.n - col).min(nr);
        let mut r = 0;
        while r < rows {
            let mr_act = (rows - r).min(mr);
            let job = TileJob {
                mr: mr_act,
                nr: nr_act,
                groups: 1,
                taps: p.k,
                a: &p.a[(r_base + r) * p.a_row..],
                a_row: p.a_row,
                a_g: 0,
                a_k: p.a_k,
                b: &p.b[col * p.b_col..],
                b_g: 0,
                b_row: p.b_row,
                b_col: p.b_col,
            };
            if tile(&job, &mut out[r * p.n + col..], p.n, 0.0).is_err() {
                return false;
            }
            r += mr_act;
        }
        col += nr_act;
    }
    true
}

/// Column band width for `n` columns spread over the worker threads, in whole
/// `nr` tiles: returns `(bands, width)`.
fn col_band(p: &Product<'_>, threads: usize) -> (usize, usize) {
    let nr = tier().nr;
    let blocks = p.n.div_ceil(nr);
    // Several bands per thread: the pool hands them out from a shared queue, so
    // the faster cores take more of them (this part has 4 high-clock cores and
    // 8 at about half their capability).
    let want = (threads * crate::par::OVERCOMMIT).min(blocks).max(1);
    let per = blocks.div_ceil(want);
    (blocks.div_ceil(per), per * nr)
}

/// Compute `cols` output columns starting at `c0` for every row into `out`
/// (row stride `ldc`). Column tiles are the outer loop so each block of `B`
/// stays hot across the row blocks that consume it.
fn tile_cols(p: &Product<'_>, out: &mut [f32], c0: usize, cols: usize, ldc: usize) -> bool {
    let t = tier();
    let (mr, nr) = (t.mr, t.nr);
    let mut col = 0;
    while col < cols {
        let nr_act = (cols - col).min(nr);
        let mut r = 0;
        while r < p.m {
            let mr_act = (p.m - r).min(mr);
            let job = TileJob {
                mr: mr_act,
                nr: nr_act,
                groups: 1,
                taps: p.k,
                a: &p.a[r * p.a_row..],
                a_row: p.a_row,
                a_g: 0,
                a_k: p.a_k,
                b: &p.b[(c0 + col) * p.b_col..],
                b_g: 0,
                b_row: p.b_row,
                b_col: p.b_col,
            };
            if tile(&job, &mut out[r * ldc + col..], ldc, 0.0).is_err() {
                return false;
            }
            r += mr_act;
        }
        col += nr_act;
    }
    true
}

/// `out = A * B` with one task per column band across all `m` rows: used when
/// the row split cannot fill the worker threads (small token counts), so each
/// column block of `B` is streamed once instead of once per row block.
fn product_cols(p: &Product<'_>, out: &mut [f32], bands: usize, cw: usize) -> Result<()> {
    let mut scratch = vec![0.0f32; bands * p.m * cw];
    let failed = AtomicBool::new(false);
    par_rows(&mut scratch, p.m * cw, |band, buf| {
        let c0 = band * cw;
        if c0 < p.n && !tile_cols(p, buf, c0, (p.n - c0).min(cw), cw) {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.load(Ordering::Relaxed) {
        return Err(Error::shape("matmul tile out of bounds"));
    }
    for r in 0..p.m {
        for band in 0..bands {
            let c0 = band * cw;
            if c0 >= p.n {
                break;
            }
            let cols = (p.n - c0).min(cw);
            out[r * p.n + c0..r * p.n + c0 + cols]
                .copy_from_slice(&scratch[(band * p.m + r) * cw..][..cols]);
        }
    }
    Ok(())
}

/// Row split: `out = A * B` spread over row blocks; every output element
/// belongs to exactly one tile so the thread split cannot change the result.
fn product_rows(p: &Product<'_>, out: &mut [f32], rows_per_task: usize) -> Result<()> {
    let failed = AtomicBool::new(false);
    par_rows(out, rows_per_task * p.n, |task, chunk| {
        let r_base = task * rows_per_task;
        let rows = chunk.len() / p.n;
        if !tile_rows(p, chunk, r_base, rows) {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.load(Ordering::Relaxed) {
        return Err(Error::shape("matmul tile out of bounds"));
    }
    Ok(())
}

/// `out = A * B`, split the way that streams less of the operands.
///
/// A row split makes every task read the whole of `B` (and a column split the
/// whole of `A`), so the two splits differ by up to a factor of the task
/// count in DRAM traffic; the split is chosen by that traffic, with the
/// column split preferred on a tie because its bands are handed out through
/// the shared queue and this part has cores of unequal capability.
pub(crate) fn product(p: &Product<'_>, out: &mut [f32]) -> Result<()> {
    if p.m == 0 || p.n == 0 {
        return Ok(());
    }
    check(p, out.len())?;
    let threads = crate::par::threads();
    let rows_per_task = task_rows(p.m, tier().mr);
    let row_tasks = p.m.div_ceil(rows_per_task);
    if super::narrow::wants(p) {
        return super::narrow::product_narrow(p, out);
    }
    let (bands, cw) = col_band(p, threads);
    if bands <= row_tasks {
        return product_rows(p, out, rows_per_task);
    }
    let b_elems = p.k as u64 * p.n as u64;
    let a_elems = p.m as u64 * p.k as u64;
    let row_traffic = row_tasks as u64 * b_elems;
    let col_traffic = bands as u64 * a_elems;
    if row_traffic < col_traffic {
        return product_rows(p, out, rows_per_task);
    }
    if super::skinny::wants(p, cw) {
        return super::skinny::product_skinny(p, out);
    }
    product_cols(p, out, bands, cw)
}

/// Same as [`product`] but runs every row tile on the calling thread.
pub(crate) fn product_serial(p: &Product<'_>, out: &mut [f32]) -> Result<()> {
    if p.m == 0 || p.n == 0 {
        return Ok(());
    }
    check(p, out.len())?;
    if !tile_rows(p, out, 0, p.m) {
        return Err(Error::shape("matmul tile out of bounds"));
    }
    Ok(())
}
