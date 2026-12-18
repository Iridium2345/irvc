//! Per-thread scratch buffers reused by the conv kernels.
//!
//! The 2-D conv panel and output chunk are sized by the convolution geometry
//! and reach several MiB (the panel for a 512-channel 3x3 conv over 128
//! positions is 2.4 MiB). Allocating and zero-filling them per call dominated
//! the small-conv path and serialised the worker threads on page faults, so
//! both come from thread-local buffers instead.
//!
//! The buffer is moved out while the closure runs, so a nested use on the same
//! thread grows a fresh buffer instead of aliasing the live one.

use std::cell::RefCell;
use std::thread::LocalKey;

thread_local! {
    static PANEL: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static TMP: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

fn with_buf<T>(
    slot: &'static LocalKey<RefCell<Vec<f32>>>,
    len: usize,
    f: impl FnOnce(&mut [f32]) -> T,
) -> T {
    let mut buf = slot.with(|b| std::mem::take(&mut *b.borrow_mut()));
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    let out = f(&mut buf[..len]);
    slot.with(|b| *b.borrow_mut() = buf);
    out
}

/// Run `f` with a scratch slice of exactly `len` floats for the conv panel.
/// The caller must write every element before reading it.
pub fn with_panel<T>(len: usize, f: impl FnOnce(&mut [f32]) -> T) -> T {
    with_buf(&PANEL, len, f)
}

/// Run `f` with a scratch slice of exactly `len` floats for a conv output
/// chunk. The caller must write every element before reading it.
pub fn with_tmp<T>(len: usize, f: impl FnOnce(&mut [f32]) -> T) -> T {
    with_buf(&TMP, len, f)
}
