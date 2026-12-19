//! Hand-off queue between the receive thread and playback.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};

#[derive(Default)]
struct QueueState {
    buf: VecDeque<f32>,
    closed: bool,
}

/// Bounded-latency hand-off between the receive thread and playback.
pub struct Queue {
    inner: Mutex<QueueState>,
    cv: Condvar,
}

impl Default for Queue {
    fn default() -> Self {
        Self::new()
    }
}

impl Queue {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(QueueState::default()),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn push(&self, x: &[f32]) {
        let mut g = self.lock();
        g.buf.extend(x.iter().copied());
        drop(g);
        self.cv.notify_all();
    }

    pub fn close(&self) {
        let mut g = self.lock();
        g.closed = true;
        drop(g);
        self.cv.notify_all();
    }

    /// Pop up to `n` samples, blocking until a full block is available, the
    /// queue is closed (returns the remainder) or all data is consumed.
    pub fn pop(&self, n: usize) -> Option<Vec<f32>> {
        let mut g = self.lock();
        loop {
            if g.buf.len() >= n {
                return Some(g.buf.drain(..n).collect());
            }
            if g.closed {
                return (!g.buf.is_empty()).then(|| g.buf.drain(..).collect());
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}
