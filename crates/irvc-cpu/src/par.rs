//! Multi-threaded row/block partitioning helpers for CPU kernels.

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
pub fn par_rows(out: &mut [f32], row: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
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
    let block = rows_per * row;
    let f = &f;
    thread::scope(|s| {
        for (gi, part) in out.chunks_mut(block).enumerate() {
            let base = gi * rows_per;
            s.spawn(move || {
                for (j, chunk) in part.chunks_mut(row).enumerate() {
                    f(base + j, chunk);
                }
            });
        }
    });
}

/// Run `f(offset, partition)` over contiguous partitions of `out` in parallel.
pub fn par_parts(out: &mut [f32], f: impl Fn(usize, &mut [f32]) + Sync + Send) {
    if out.is_empty() {
        return;
    }
    let nt = threads().min(out.len());
    if nt <= 1 || out.len() < 8192 {
        f(0, out);
        return;
    }
    let chunk = out.len().div_ceil(nt);
    let f = &f;
    thread::scope(|s| {
        for (i, part) in out.chunks_mut(chunk).enumerate() {
            let off = i * chunk;
            s.spawn(move || f(off, part));
        }
    });
}
