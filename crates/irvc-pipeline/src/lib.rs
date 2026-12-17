//! Iridium RVC v2 offline pipeline stages and audio utilities.

pub mod audio;
pub mod config;
pub mod f0;
pub mod index;
pub mod mel;
pub mod metrics;
pub mod npy;
pub mod numpy_rng;
pub mod pipeline;
pub mod post;
pub mod resample;
pub mod wav;

use std::path::{Path, PathBuf};

/// Resolve a fixture/model directory from an env var or a default relative path.
pub fn resolve_dir(env: &str, default_rel: &str) -> PathBuf {
    if let Ok(v) = std::env::var(env) {
        return PathBuf::from(v);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(default_rel)
}

pub fn fixtures_dir() -> PathBuf {
    resolve_dir("IRVC_V2_FIXTURES", "../../fixtures/golden")
}

pub fn model_dir() -> PathBuf {
    resolve_dir("IRVC_V2_MODEL_DIR", "../../../output_model/onnx/linxi")
}

pub fn share_dir() -> PathBuf {
    resolve_dir("IRVC_V2_SHARE_DIR", "../../../deploy/onnx-e2e")
}

/// Report whether a file exists, for explicit test skips.
pub fn require(path: &Path) -> Option<PathBuf> {
    path.is_file().then(|| path.to_path_buf())
}
