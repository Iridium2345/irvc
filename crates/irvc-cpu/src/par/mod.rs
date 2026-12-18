//! Multi-threaded row/block partitioning helpers for CPU kernels.
//!
//! Work runs on a process-wide worker pool created on first use (see
//! [`pool`]). Spawning a scoped thread per call costs ~0.12 ms on 12 cores,
//! which dominated the small kernels, so submissions are queued to persistent
//! workers instead.

mod pool;

use std::sync::OnceLock;
use std::thread;

static THREADS: OnceLock<usize> = OnceLock::new();

/// Worker thread count available to the CPU backend.
///
/// Cached after the first call: the query costs ~13 us on this host and every
/// `par_rows`/`par_parts` submission pays it.
pub fn threads() -> usize {
    *THREADS.get_or_init(|| {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })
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
///
/// The work is split into several chunks per worker rather than exactly one:
/// the pool hands chunks out from a shared queue, so faster cores take more of
/// them, while a fixed one-chunk-per-thread split would let the slowest core
/// decide the completion time. This part has 4 high-clock cores and 8 at about
/// half their capability.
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
    let want = (nt * OVERCOMMIT).min(total);
    let rows_per = total.div_ceil(want);
    pool::run_parts(out, rows_per * row, row, rows_per, &f);
}

/// Chunks per worker [`par_rows`] aims for, so the shared queue can rebalance
/// work across cores of different capability.
pub const OVERCOMMIT: usize = 3;

/// Smallest partition worth a worker-pool submission: below this the ~45 us
/// dispatch latency exceeds the single-thread SIMD work.
pub const PAR_MIN_ELEMS: usize = 1 << 19;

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
    let want = (nt * OVERCOMMIT).min(out.len());
    let chunk = out.len().div_ceil(want);
    pool::run_parts(out, chunk, chunk, chunk, &f);
}

/// Run `f(offset, chunk)` over contiguous chunks of `out` of any `Send` element
/// type in parallel on the worker pool. Unlike [`par_parts`] there is no
/// element-count threshold: callers use this when each element is expensive.
pub fn par_chunks<T, F>(out: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    if out.is_empty() {
        return;
    }
    let nt = threads().min(out.len());
    if nt <= 1 {
        f(0, out);
        return;
    }
    let want = (nt * OVERCOMMIT).min(out.len());
    let chunk = out.len().div_ceil(want);
    pool::run_parts(out, chunk, chunk, chunk, &f);
}
