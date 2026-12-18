//! Narrow product path: row split over 8x8 micro-tiles for `1..=8` columns.
//!
//! `product` splits the rows over the pool, and a product whose `n` fits one
//! narrow tile is streamed row-block by row-block with the AVX2 narrow tile
//! instead of the 8x32 default tile. Row blocks are dispatched in `MR`-row
//! units so the shared queue can rebalance work across cores of unequal
//! capability.

use std::sync::atomic::{AtomicBool, Ordering};

use irvc_core::{Error, Result};

use super::product::Product;
use crate::kernels::narrow::{self, MR, NR, NarrowJob};
use crate::par::par_rows;

/// Smallest reduction length worth the narrow path.
const MIN_REDUCTION: usize = 64;

/// Whether this product should take the narrow path: plain row-major
/// operands with at most one narrow tile's columns and enough reduction work.
pub(crate) fn wants(p: &Product<'_>) -> bool {
    narrow::available() && p.b_col == 1 && p.a_k == 1 && p.n <= NR && p.k >= MIN_REDUCTION
}

pub(crate) fn product_narrow(p: &Product<'_>, out: &mut [f32]) -> Result<()> {
    if p.k == 0 {
        return Err(Error::shape("matmul reduction length is zero"));
    }
    if out.len() < p.m * p.n {
        return Err(Error::shape("matmul output too small"));
    }
    let failed = AtomicBool::new(false);
    par_rows(out, MR * p.n, |task, rows_chunk| {
        if !run_row_block(p, rows_chunk, task * MR) {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.load(Ordering::Relaxed) {
        return Err(Error::shape("narrow tile out of bounds"));
    }
    Ok(())
}

/// Compute the `rows_chunk` rows starting at `r_base` with the narrow tile.
fn run_row_block(p: &Product<'_>, rows_chunk: &mut [f32], r_base: usize) -> bool {
    let rows = rows_chunk.len() / p.n;
    let mut r = 0;
    while r < rows {
        let mr = (rows - r).min(MR);
        let job = NarrowJob {
            a: &p.a[(r_base + r) * p.a_row..],
            a_row: p.a_row,
            b: p.b,
            b_row: p.b_row,
            k: p.k,
            mr,
            nr: p.n,
        };
        if narrow::tile(&job, &mut rows_chunk[r * p.n..], p.n).is_err() {
            return false;
        }
        r += mr;
    }
    true
}
