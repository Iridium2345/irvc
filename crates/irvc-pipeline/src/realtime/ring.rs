//! Input sample ring buffer with absolute sample positions and arrival times.

use std::collections::VecDeque;
use std::time::Instant;

/// Linear input buffer of the sliding window scheduler.
///
/// `buf[0]` has absolute input index `base`; each pushed block records its
/// exclusive end index and arrival time so the engine can measure latency of
/// an emitted chunk relative to the block that delivered its samples.
pub struct SampleRing {
    buf: Vec<f32>,
    base: u64,
    arrivals: VecDeque<(u64, Instant)>,
}

impl SampleRing {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            base: 0,
            arrivals: VecDeque::new(),
        }
    }

    /// Number of buffered samples.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Append one input block with its arrival time.
    pub fn push(&mut self, samples: &[f32], at: Instant) {
        self.buf.extend_from_slice(samples);
        let end = self.base + self.buf.len() as u64;
        self.arrivals.push_back((end, at));
    }

    /// First `n` samples of the buffer (the current window).
    pub fn window(&self, n: usize) -> &[f32] {
        &self.buf[..n]
    }

    /// Drop the first `n` samples and advance the absolute position.
    pub fn discard(&mut self, n: usize) {
        let n = n.min(self.buf.len());
        self.buf.drain(..n);
        self.base += n as u64;
        while let Some(&(end, _)) = self.arrivals.front() {
            if end <= self.base {
                self.arrivals.pop_front();
            } else {
                break;
            }
        }
    }

    /// Arrival time of the block containing absolute sample `index`.
    pub fn arrival_of(&self, index: u64) -> Option<Instant> {
        self.arrivals
            .iter()
            .find(|(end, _)| index < *end)
            .map(|(_, t)| *t)
    }

    /// Absolute index of the first buffered sample.
    pub fn base(&self) -> u64 {
        self.base
    }
}

impl Default for SampleRing {
    fn default() -> Self {
        Self::new()
    }
}
