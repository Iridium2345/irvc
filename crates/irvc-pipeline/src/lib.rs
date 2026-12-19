//! Iridium RVC v2 offline pipeline stages and audio utilities.

pub mod audio;
pub mod autotune;
pub mod config;
pub mod denoise;
pub mod export;
pub mod f0;
pub mod f0_repair;
pub mod formant;
pub mod index;
pub mod mel;
pub mod metrics;
pub mod npy;
pub mod numpy_rng;
pub mod pipeline;
pub mod post;
pub mod post_fx;
pub mod post_lp;
pub mod protect;
pub mod realtime;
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

/// Fixtures directory for a config path: `IRVC_V2_FIXTURES` when set, else the
/// config's parent when it holds `mel_basis_htk.npy`, else `fixtures/golden`.
pub fn fixtures_for(config: &Path) -> PathBuf {
    if let Ok(v) = std::env::var("IRVC_V2_FIXTURES") {
        return PathBuf::from(v);
    }
    if let Some(parent) = config.parent()
        && parent.join("mel_basis_htk.npy").is_file()
    {
        return parent.to_path_buf();
    }
    let cwd = PathBuf::from("fixtures/golden");
    if cwd.join("mel_basis_htk.npy").is_file() {
        return cwd;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden")
}

pub fn fixtures_dir() -> PathBuf {
    resolve_dir("IRVC_V2_FIXTURES", "../../fixtures/golden")
}

/// Default inference config path: `IRVC_V2_CONFIG` when set, else the repo
/// root `irvc-v2.toml` (the single config file).
pub fn config_path() -> PathBuf {
    resolve_dir("IRVC_V2_CONFIG", "../../irvc-v2.toml")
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
