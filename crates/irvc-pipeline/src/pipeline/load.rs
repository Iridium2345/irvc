//! Pipeline loading and configuration validation.

use std::path::Path;
use std::sync::Arc;

use irvc_core::{Error, Result};

use super::OfflinePipeline;
use super::cache::{cached_basis, cached_graph, cached_index, cached_meta};
use crate::config::{ModelMeta, Params};
use crate::index::IvfFlatIndex;

impl OfflinePipeline {
    /// Load model metadata, graphs, mel basis and index from directories.
    ///
    /// Each artefact comes from the process-local cache, so a second load of
    /// unchanged files reuses the loaded objects.
    pub fn load(
        model_dir: &Path,
        share_dir: &Path,
        fixtures_dir: &Path,
        params: Params,
    ) -> Result<Self> {
        params.validate_config()?;
        let meta = cached_meta(&model_dir.join("model.toml"))?;
        validate_meta(&params, &meta)?;
        let embedder = embedder_path(share_dir, &meta)?;
        let rmvpe_path = share_dir.join("rmvpe.onnx");
        let gen_path = gen_path(model_dir, &meta, &params);
        require_file(&embedder, "contentvec")?;
        require_file(&rmvpe_path, "rmvpe")?;
        require_file(&gen_path, "generator")?;
        let contentvec = cached_graph(&embedder, params.rnd_seed)?;
        let rmvpe = cached_graph(&rmvpe_path, params.rnd_seed)?;
        let generator = cached_graph(&gen_path, params.rnd_seed)?;
        let mel_basis = cached_basis(&fixtures_dir.join("mel_basis_htk.npy"))?;
        let index = load_index(model_dir, &meta, &params)?;
        Ok(Self {
            meta: (*meta).clone(),
            params,
            contentvec,
            rmvpe,
            generator,
            mel_basis,
            index,
        })
    }
}

fn validate_meta(params: &Params, meta: &ModelMeta) -> Result<()> {
    if params.sample_rate != meta.sample_rate {
        return Err(Error::params(format!(
            "params sample_rate {} != model.toml sample_rate {}",
            params.sample_rate, meta.sample_rate
        )));
    }
    if meta.f0_method != "rmvpe" || params.f0_method != "rmvpe" {
        return Err(Error::model(format!(
            "unsupported f0 method model=`{}` params=`{}`",
            meta.f0_method, params.f0_method
        )));
    }
    Ok(())
}

fn embedder_path(share_dir: &Path, meta: &ModelMeta) -> Result<std::path::PathBuf> {
    match meta.embedder_method.as_str() {
        "contentvec" => Ok(share_dir.join("vec-768-layer-12.onnx")),
        other => Err(Error::model(format!(
            "unsupported embedder_method `{other}`"
        ))),
    }
}

fn require_file(path: &Path, label: &str) -> Result<()> {
    if path.is_file() {
        return Ok(());
    }
    Err(Error::model(format!(
        "{label} model missing: {}",
        path.display()
    )))
}

fn gen_path(model_dir: &Path, meta: &ModelMeta, params: &Params) -> std::path::PathBuf {
    if params.model_path.is_empty() {
        model_dir.join(&meta.model_path)
    } else {
        model_dir.join(&params.model_path)
    }
}

/// Generator ONNX path resolved from `model.toml` plus the config overrides.
pub fn generator_path(model_dir: &Path, params: &Params) -> Result<std::path::PathBuf> {
    let meta = cached_meta(&model_dir.join("model.toml"))?;
    Ok(gen_path(model_dir, &meta, params))
}

fn load_index(
    model_dir: &Path,
    meta: &ModelMeta,
    params: &Params,
) -> Result<Option<Arc<IvfFlatIndex>>> {
    let rel = if params.index_path.is_empty() {
        meta.index_path.clone()
    } else {
        Some(params.index_path.clone())
    };
    match &rel {
        Some(rel) if params.index_rate > 0.0 => {
            let idx = cached_index(&model_dir.join(rel))?;
            if idx.d != meta.feature_dim {
                return Err(Error::shape(format!(
                    "index dim {} != feature_dim {}",
                    idx.d, meta.feature_dim
                )));
            }
            Ok(Some(idx))
        }
        _ => Ok(None),
    }
}
