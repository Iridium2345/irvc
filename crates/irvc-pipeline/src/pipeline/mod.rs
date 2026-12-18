//! Offline voice-conversion pipeline: ContentVec + RMVPE + index + generator + post.

mod convert;
mod hop;
mod load;
mod stages;

use crate::config::{ModelMeta, Params};
use crate::index::IvfFlatIndex;
use irvc_graph::Graph;

pub use hop::{HopPipeline, HopResult};

pub(super) const PAD_SECONDS: usize = 3;
pub(super) const HUBERT_SR: u32 = 16000;
pub(super) const F0_HOP_16K: usize = 160;

/// Per-stage backend bindings; stages may run on different compute backends.
pub struct StageBackends<'a> {
    pub features: &'a dyn irvc_backend::Backend,
    pub f0: &'a dyn irvc_backend::Backend,
    pub generator: &'a dyn irvc_backend::Backend,
}

/// Timing summary of one offline conversion.
#[derive(Debug, Clone, Default)]
pub struct ConvertMetrics {
    pub total_ms: f64,
    pub rtf: f32,
    pub stage_ms: Vec<(String, f64)>,
}

/// Offline conversion output.
pub struct ConvertResult {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
    pub metrics: ConvertMetrics,
}

/// Loaded offline pipeline (three graphs + mel basis + optional index).
pub struct OfflinePipeline {
    pub meta: ModelMeta,
    pub params: Params,
    pub contentvec: Graph,
    pub rmvpe: Graph,
    pub generator: Graph,
    pub mel_basis: Vec<f32>,
    pub index: Option<IvfFlatIndex>,
}
