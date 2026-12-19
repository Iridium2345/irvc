//! Latency and backlog statistics of a realtime engine run.

/// Latency/backlog statistics of a run.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub hops: u64,
    pub latencies_ms: Vec<f64>,
    pub max_backlog_ms: f64,
    pub hop_wall_ms: Vec<f64>,
}

impl Stats {
    /// 95th percentile of emitted-chunk latencies (ms).
    pub fn p95_latency_ms(&self) -> f64 {
        percentile(&self.latencies_ms, 0.95)
    }

    /// 95th percentile of hop wall times (ms).
    pub fn p95_hop_ms(&self) -> f64 {
        percentile(&self.hop_wall_ms, 0.95)
    }
}

fn percentile(xs: &[f64], p: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((v.len() as f64 * p).ceil() as usize).saturating_sub(1);
    v[idx.min(v.len() - 1)]
}
