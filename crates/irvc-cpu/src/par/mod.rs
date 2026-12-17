//! Multi-threaded row/block partitioning helpers for CPU kernels.
//!
//! Work runs on a process-wide worker pool created on first use (see
//! [`pool`]). Spawning a scoped thread per call costs ~0.12 ms on 12 cores,
//! which dominated the small kernels, so submissions are queued to persistent
//! workers instead.

mod pool;

use std::thread;

/// Worker thread count available to the CPU backend.
pub fn threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Row-block size that spreads `rows` rows across the worker threads, in
/// multiples of the micro-tile height `mr` and capped so per-task state stays
/// cache resident.
pub fn task_rows(rows: usize, mr: usize) -> usize {
    let want = threads().max(1) * 2;
    let per = rows.div_ceil(want).max(mr);
    let per = per.div_ceil(mr) * mr;
    per.min(128.max(mr))
}

/// Split `out` into rows of `row` elements and run `f(row_index, row_slice)` in parallel.
pub fn par_rows<F>(out: &mut [f32], row: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync + Send,
{
    if row == 0 || out.is_empty() {
        return;
    }
    let total = out.len() / row;
    let nt = threads().min(total);
    if nt <= 1 {
        for (i, chunk) in out.chunks_mut(row).enumerate() {
            f(i, chunk);
        }
        return;
    }
    let rows_per = total.div_ceil(nt);
    pool::run_parts(out, rows_per * row, row, rows_per, &f);
}

/// Smallest partition worth a worker-pool submission: below this the ~45 us
/// dispatch latency exceeds the single-thread SIMD work.
pub const PAR_MIN_ELEMS: usize = 1 << 18;

/// Run `f(offset, partition)` over contiguous partitions of `out` in parallel.
pub fn par_parts<F>(out: &mut [f32], f: F)
where
    F: Fn(usize, &mut [f32]) + Sync + Send,
{
    if out.is_empty() {
        return;
    }
    let nt = threads().min(out.len());
    if nt <= 1 || out.len() < PAR_MIN_ELEMS {
        f(0, out);
        return;
    }
    let chunk = out.len().div_ceil(nt);
    pool::run_parts(out, chunk, chunk, chunk, &f);
}
