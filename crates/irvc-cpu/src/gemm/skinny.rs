//! Skinny product path: streams `B` in 128-column (512 B) strips.
//!
//! A product with few output rows cannot fill the pool from the row split, so
//! `product` falls back to column bands of `product_cols`; for `n=768` those
//! bands are 32 columns wide and walk `B` in 128 B strips (~10 GB/s from DRAM
//! on this part). The wide tile in [`crate::kernels::wide`] consumes 512 B
//! strips (~27-30 GB/s). This path splits `n` into 128-column bands and `k`
//! into fixed-order chunks so the pool has tasks, with each output element the
//! sum of its chunks in ascending chunk order.

use std::sync::atomic::{AtomicBool, Ordering};

use irvc_core::{Error, Result};

use super::product::Product;
use crate::kernels::wide::{self, MR, NR, WideJob};
use crate::par::{par_rows, threads};

/// Chunks the pool aims for per worker thread: the shared queue rebalances
/// work across cores of unequal capability.
const TASKS_PER_THREAD: usize = 2;
/// Largest `B` strip (bytes) one task keeps resident across its row pairs.
const STRIP_BYTES: usize = 512 * 1024;
/// Smallest reduction chunk worth its partial output buffer.
const MIN_SPLIT_K: usize = 64;
/// Largest row count for which re-reading a strip per row pair stays cheap.
const MAX_ROWS: usize = 56;
/// Smallest `n` worth 128-column bands.
const MIN_COLS: usize = 768;
/// Smallest reduction length worth the partial buffers.
const MIN_REDUCTION: usize = 512;

/// Whether `product` should use the wide path for this shape: plain row-major
/// operands, few output rows, and default column bands narrower than one wide
/// strip.
pub(crate) fn wants(p: &Product<'_>, cw: usize) -> bool {
    wide::available()
        && p.b_col == 1
        && p.a_k == 1
        && p.m <= MAX_ROWS
        && p.n >= MIN_COLS
        && p.k >= MIN_REDUCTION
        && cw < NR
}

fn k_splits(bands: usize, k: usize) -> usize {
    let by_tasks = (threads() * TASKS_PER_THREAD).div_ceil(bands).max(1);
    let by_strip = (k * NR * 4).div_ceil(STRIP_BYTES).max(1);
    let cap = (k / MIN_SPLIT_K).max(1);
    by_tasks.max(by_strip).min(cap)
}

pub(crate) fn product_skinny(p: &Product<'_>, out: &mut [f32]) -> Result<()> {
    if p.k == 0 {
        return Err(Error::shape("matmul reduction length is zero"));
    }
    if out.len() < p.m * p.n {
        return Err(Error::shape("matmul output too small"));
    }
    let bands = p.n.div_ceil(NR);
    let ks = k_splits(bands, p.k);
    // Each task writes the `cols` valid columns of every row it owns; `reduce`
    // reads only those columns.
    crate::scratch::with_tmp(bands * ks * p.m * NR, |scratch| {
        run_tasks(p, scratch, ks)?;
        reduce(p, out, scratch, bands, ks);
        Ok(())
    })
}

fn run_tasks(p: &Product<'_>, scratch: &mut [f32], ks: usize) -> Result<()> {
    let failed = AtomicBool::new(false);
    par_rows(scratch, p.m * NR, |task, buf| {
        let band = task / ks;
        if !band_task(p, buf, band, task % ks, ks) {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.load(Ordering::Relaxed) {
        return Err(Error::shape("matmul tile out of bounds"));
    }
    Ok(())
}

/// Compute one `(band, k chunk)` partial: `m` rows of `NR` columns in `buf`.
fn band_task(p: &Product<'_>, buf: &mut [f32], band: usize, ki: usize, ks: usize) -> bool {
    let c0 = band * NR;
    let cols = (p.n - c0).min(NR);
    let k0 = ki * p.k / ks;
    let k1 = (ki + 1) * p.k / ks;
    let b = &p.b[k0 * p.b_row + c0..];
    let mut rp = 0;
    while rp < p.m {
        let mr = (p.m - rp).min(MR);
        let job = WideJob {
            a: &p.a[rp * p.a_row + k0..],
            a_row: p.a_row,
            b,
            b_row: p.b_row,
            k: k1 - k0,
            mr,
            nr: cols,
        };
        if wide::tile(&job, &mut buf[rp * NR..], NR, 0.0).is_err() {
            return false;
        }
        rp += mr;
    }
    true
}

/// Gather the band partials into `out` in row-major order, summing each
/// element's chunks in ascending chunk order.
fn reduce(p: &Product<'_>, out: &mut [f32], scratch: &[f32], bands: usize, ks: usize) {
    let span = p.m * NR;
    for r in 0..p.m {
        for band in 0..bands {
            let c0 = band * NR;
            let cols = (p.n - c0).min(NR);
            let dst = &mut out[r * p.n + c0..r * p.n + c0 + cols];
            let base = band * ks * span + r * NR;
            dst.copy_from_slice(&scratch[base..base + cols]);
            for ki in 1..ks {
                let src = &scratch[base + ki * span..base + ki * span + cols];
                for (d, s) in dst.iter_mut().zip(src) {
                    *d += *s;
                }
            }
        }
    }
}
