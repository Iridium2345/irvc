//! Offline voice-conversion pipeline: ContentVec + RMVPE + index + generator + post.

mod align;
mod cache;
mod convert;
mod front_reuse;
mod hop;
mod load;
mod refine;
mod stages;
mod window;

use std::sync::Arc;

use crate::config::{ModelMeta, Params};
use crate::index::IvfFlatIndex;
use irvc_graph::Graph;

pub use cache::{cached_basis, cached_graph, cached_index, cached_meta, clear as clear_caches};
pub use hop::{HopPipeline, HopResult};
pub use load::generator_path;

pub(super) const PAD_SECONDS: usize = 3;
pub(super) const HUBERT_SR: u32 = 16000;
pub(super) const F0_HOP_16K: usize = 160;

/// Per-stage backend bindings; stages may run on different compute backends.
pub struct StageBackends<'a> {
    pub features: &'a dyn irvc_backend::Backend,
    pub f0: &'a dyn irvc_backend::Backend,
    pub generator: &'a dyn irvc_backend::Backend,
}

impl StageBackends<'_> {
    /// Whether the two front stages (ContentVec and RMVPE) may run
    /// concurrently on their backends.
    ///
    /// Both stages on Vulkan would submit to two queues of one device: the
    /// driver time-slices them, stretching how long an in-flight batch stays
    /// in the queue and risking the device watchdog. Those two stages run one
    /// after the other; CPU stages on the thread pool, and stages on different
    /// devices, keep running concurrently.
    pub(super) fn front_parallel(&self) -> bool {
        front_parallel(self.features.kind(), self.f0.kind())
    }
}

/// Rule behind [`StageBackends::front_parallel`].
pub(super) fn front_parallel(
    features: irvc_backend::BackendKind,
    f0: irvc_backend::BackendKind,
) -> bool {
    !(features == irvc_backend::BackendKind::Vulkan && f0 == irvc_backend::BackendKind::Vulkan)
}

#[cfg(test)]
mod front_parallel_tests {
    use super::front_parallel;
    use irvc_backend::BackendKind::{Cpu, Vulkan};

    #[test]
    fn vulkan_front_stages_do_not_run_concurrently() {
        assert!(!front_parallel(Vulkan, Vulkan));
        assert!(front_parallel(Cpu, Cpu));
        assert!(front_parallel(Cpu, Vulkan));
        assert!(front_parallel(Vulkan, Cpu));
    }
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
///
/// The graphs, mel basis and index are process-local cached artefacts shared
/// through `Arc`; see [`cache`].
pub struct OfflinePipeline {
    pub meta: ModelMeta,
    pub params: Params,
    pub contentvec: Arc<Graph>,
    pub rmvpe: Arc<Graph>,
    pub generator: Arc<Graph>,
    pub mel_basis: Arc<Vec<f32>>,
    pub index: Option<Arc<IvfFlatIndex>>,
}
