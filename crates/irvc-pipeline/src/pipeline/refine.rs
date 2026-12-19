//! Offline refinement passes: stage-time accumulation and the derived pipeline
//! used for extra refinement passes.

use std::sync::Arc;

use irvc_core::{Error, Result};

use super::OfflinePipeline;
use crate::config::Params;

/// Accumulated stage times (ms) across conversion passes.
#[derive(Default)]
pub(super) struct StageMs {
    contentvec: f64,
    rmvpe: f64,
    index: f64,
    generator: f64,
}

impl StageMs {
    pub(super) fn add_front(&mut self, contentvec: f64, rmvpe: f64) {
        self.contentvec += contentvec;
        self.rmvpe += rmvpe;
    }

    pub(super) fn add_index(&mut self, ms: f64) {
        self.index += ms;
    }

    pub(super) fn add_generator(&mut self, ms: f64) {
        self.generator += ms;
    }

    pub(super) fn into_vec(self, post_ms: f64) -> Vec<(String, f64)> {
        vec![
            ("contentvec".to_string(), self.contentvec),
            ("rmvpe".to_string(), self.rmvpe),
            ("index".to_string(), self.index),
            ("generator".to_string(), self.generator),
            ("post".to_string(), post_ms),
        ]
    }
}

/// Pipeline for one refinement pass: same models and parameters except `pitch`
/// and `proposed_pitch` are cleared so the pass refines the audio instead of
/// shifting it again.
pub(super) fn refine_pipeline(pipe: &OfflinePipeline) -> OfflinePipeline {
    let mut params = pipe.params.clone();
    params.pitch = 0;
    params.proposed_pitch = false;
    params.refine_passes = 0;
    OfflinePipeline {
        meta: pipe.meta.clone(),
        params,
        contentvec: Arc::clone(&pipe.contentvec),
        rmvpe: Arc::clone(&pipe.rmvpe),
        generator: Arc::clone(&pipe.generator),
        mel_basis: Arc::clone(&pipe.mel_basis),
        index: pipe.index.clone(),
    }
}

/// Reject `refine_passes > 0` on realtime paths (offline-only).
pub(super) fn reject_realtime_refine(p: &Params) -> Result<()> {
    if p.refine_passes > 0 {
        return Err(Error::params(
            "refine_passes > 0 is offline-only (not supported by realtime)",
        ));
    }
    Ok(())
}
