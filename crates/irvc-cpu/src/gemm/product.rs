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
fn tile_rows(p: &Product<'_>, out: &mut [f32], r_base: usize, rows: usize) -> bool {
    let t = tier();
    let (mr, nr) = (t.mr, t.nr);
    let mut r = 0;
    while r < rows {
        let mr_act = (rows - r).min(mr);
        let mut col = 0;
        while col < p.n {
            let nr_act = (p.n - col).min(nr);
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
            col += nr_act;
        }
        r += mr_act;
    }
    true
}

/// `out = A * B`, spreading row blocks over the worker threads. Every output
/// element belongs to exactly one tile, so the thread split cannot change the
/// result.
pub(crate) fn product(p: &Product<'_>, out: &mut [f32]) -> Result<()> {
    if p.m == 0 || p.n == 0 {
        return Ok(());
    }
    check(p, out.len())?;
    let rows_per_task = task_rows(p.m, tier().mr);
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
