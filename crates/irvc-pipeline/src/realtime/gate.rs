//! Per-block VAD gate history: remembers each input block's gate decision
//! with its absolute sample span so a hop is gated on the blocks it covers,
//! not on the latest block (the ring holds lookahead beyond the chunk).

use std::collections::VecDeque;

/// Gate decisions indexed by absolute input sample spans `[start, end)`.
pub struct GateHist {
    blocks: VecDeque<(u64, u64, bool)>,
}

impl GateHist {
    /// Empty history.
    pub fn new() -> Self {
        Self {
            blocks: VecDeque::new(),
        }
    }

    /// Record the gate decision of one input block `[start, end)`.
    pub fn record(&mut self, start: u64, end: u64, voiced: bool) {
        self.blocks.push_back((start, end, voiced));
    }

    /// Whether any block overlapping `[start, end)` was voiced.
    pub fn voiced(&self, start: u64, end: u64) -> bool {
        self.blocks
            .iter()
            .any(|&(bs, be, v)| v && be > start && bs < end)
    }

    /// Drop blocks that end at or before sample `base`.
    pub fn trim(&mut self, base: u64) {
        while self.blocks.front().is_some_and(|&(_, end, _)| end <= base) {
            self.blocks.pop_front();
        }
    }
}

impl Default for GateHist {
    fn default() -> Self {
        Self::new()
    }
}
