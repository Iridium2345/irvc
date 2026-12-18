//! Persistent worker pool backing [`super::par_rows`], [`super::par_parts`] and
//! [`super::par_chunks`].
//!
//! Safety contract of the queue: every slice pointer handed to a task is
//! derived from a part of the caller's `&mut [T]` (any `Send` element type),
//! the parts are disjoint, and the caller blocks until its submission's pending count reaches zero,
//! so the borrowed data outlive every task. A task never waits on another
//! submission, and a partitioning call made from a worker thread runs inline,
//! so a submission cannot deadlock against the pool.

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;

use super::threads;

/// Arguments of one queued task: start index, row stride, element pointer and
/// element count. See the module docs for the pointer lifetime contract.
#[derive(Clone, Copy)]
struct TaskArgs {
    key: usize,
    row: usize,
    ptr: *mut u8,
    len: usize,
}

/// Type-erased task; `call` evaluates the closure erased into `f`.
#[derive(Clone, Copy)]
struct Task {
    call: unsafe fn(*const (), TaskArgs),
    f: *const (),
    args: TaskArgs,
}

// SAFETY: the erased closure is `Sync + Send` behind `f`, and the slice
// pointer is uniquely owned by this task and valid until the submitting call
// has observed completion (module safety contract).
unsafe impl Send for Task {}

/// Completion state shared by all tasks of one submission.
struct Job {
    pending: AtomicUsize,
    gate: Mutex<()>,
    cv: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send + 'static>>>,
}

struct Item {
    task: Task,
    job: Arc<Job>,
}

struct Pool {
    queue: Mutex<VecDeque<Item>>,
    cv: Condvar,
}

static POOL: OnceLock<Pool> = OnceLock::new();

thread_local! {
    static IN_WORKER: Cell<bool> = const { Cell::new(false) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // No lock in this module guards an invariant that a panic could break, so
    // a poisoned lock is recovered rather than propagated.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        for i in 0..threads().max(1) {
            thread::Builder::new()
                .name(format!("irvc-cpu-{i}"))
                .spawn(worker_loop)
                .expect("spawn irvc-cpu worker thread");
        }
        Pool {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        }
    })
}

fn worker_loop() {
    IN_WORKER.with(|w| w.set(true));
    let pool = pool();
    loop {
        let item = {
            let mut q = lock(&pool.queue);
            loop {
                if let Some(item) = q.pop_front() {
                    break item;
                }
                q = pool.cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        run_item(item);
    }
}

fn run_item(Item { task, job }: Item) {
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the submitter guarantees operand validity until it observes
        // `pending == 0`; `call` matches the closure type behind `f`.
        unsafe { (task.call)(task.f, task.args) };
    }));
    if let Err(p) = res {
        let mut slot = lock(&job.panic);
        if slot.is_none() {
            *slot = Some(p);
        }
    }
    if job.pending.fetch_sub(1, Ordering::AcqRel) == 1 {
        let _g = lock(&job.gate);
        job.cv.notify_all();
    }
}

/// Run `tasks` on the worker pool; a call from a worker thread executes them
/// inline so a nested partition cannot deadlock against the pool.
fn dispatch(tasks: Vec<Task>) {
    if tasks.is_empty() {
        return;
    }
    let nested = IN_WORKER.with(|w| w.get());
    if tasks.len() == 1 || nested || threads() <= 1 {
        for t in tasks {
            // SAFETY: same contract as `run_item`.
            unsafe { (t.call)(t.f, t.args) };
        }
        return;
    }
    let job = Arc::new(Job {
        pending: AtomicUsize::new(tasks.len()),
        gate: Mutex::new(()),
        cv: Condvar::new(),
        panic: Mutex::new(None),
    });
    let pool = pool();
    {
        let mut q = lock(&pool.queue);
        for task in tasks {
            q.push_back(Item {
                task,
                job: job.clone(),
            });
        }
        pool.cv.notify_all();
    }
    help(pool, &job);
    let payload = lock(&job.panic).take();
    if let Some(p) = payload {
        resume_unwind(p);
    }
}

/// Wait for `job`, taking tasks from the pool queue in the meantime.
///
/// The submitting thread is already awake, so instead of blocking on the
/// completion condvar it drains work from the same queue the workers pop
/// from: the split stays work-stealing and one more core helps.
fn help(pool: &'static Pool, job: &Arc<Job>) {
    while job.pending.load(Ordering::Acquire) != 0 {
        let next = {
            let mut q = lock(&pool.queue);
            q.pop_front()
        };
        if let Some(item) = next {
            run_item(item);
            continue;
        }
        let mut g = lock(&job.gate);
        while job.pending.load(Ordering::Acquire) != 0 {
            g = job.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        return;
    }
}

/// Trampoline: runs the row chunks of one queued part.
unsafe fn part_rows<T, F>(f: *const (), args: TaskArgs)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    // SAFETY: `f` is the `&F` passed by `run_parts`; the slice is this task's
    // exclusive part and lives until the submission completes.
    let f = unsafe { &*f.cast::<F>() };
    let part = unsafe { std::slice::from_raw_parts_mut(args.ptr.cast::<T>(), args.len) };
    for (j, chunk) in part.chunks_mut(args.row).enumerate() {
        f(args.key + j, chunk);
    }
}

/// Trampoline: runs one contiguous part in one call.
unsafe fn part_block<T, F>(f: *const (), args: TaskArgs)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    // SAFETY: as in `part_rows`.
    let f = unsafe { &*f.cast::<F>() };
    let part = unsafe { std::slice::from_raw_parts_mut(args.ptr.cast::<T>(), args.len) };
    f(args.key, part);
}

/// Split `out` into disjoint parts of `block` elements and run `f` on each
/// part (in `row`-sized chunks when `row != block`) on the pool.
pub(super) fn run_parts<T, F>(out: &mut [T], block: usize, row: usize, key_step: usize, f: &F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    let call: unsafe fn(*const (), TaskArgs) = part_rows::<T, F>;
    let block_call: unsafe fn(*const (), TaskArgs) = part_block::<T, F>;
    let call = if row == block { block_call } else { call };
    let fptr = f as *const F as *const ();
    let tasks: Vec<Task> = out
        .chunks_mut(block)
        .enumerate()
        .map(|(gi, part)| Task {
            call,
            f: fptr,
            args: TaskArgs {
                key: gi * key_step,
                row,
                ptr: part.as_mut_ptr().cast::<u8>(),
                len: part.len(),
            },
        })
        .collect();
    dispatch(tasks);
}
