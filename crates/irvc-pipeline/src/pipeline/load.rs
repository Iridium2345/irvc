//! Pipeline loading and configuration validation.

use std::path::{Path, PathBuf};

use irvc_core::{Error, Result};
use irvc_graph::Graph;

use super::OfflinePipeline;
use crate::config::{ModelMeta, Params};
use crate::index::IvfFlatIndex;
use crate::mel;

impl OfflinePipeline {
    /// Load model metadata, graphs, mel basis and index from directories.
    pub fn load(
        model_dir: &Path,
        share_dir: &Path,
        fixtures_dir: &Path,
        params: Params,
    ) -> Result<Self> {
        params.validate_config()?;
        let meta = ModelMeta::from_file(&model_dir.join("model.toml"))?;
        validate_meta(&params, &meta)?;
        let embedder = embedder_path(share_dir, &meta)?;
        let contentvec = load_graph(&embedder, "contentvec", params.rnd_seed)?;
        let rmvpe = load_graph(&share_dir.join("rmvpe.onnx"), "rmvpe", params.rnd_seed)?;
        let generator = load_graph(
            &model_dir.join(&meta.model_path),
            "generator",
            params.rnd_seed,
        )?;
        let mel_basis = mel::load_basis(&fixtures_dir.join("mel_basis_htk.npy"))?;
        let index = load_index(model_dir, &meta, &params)?;
        Ok(Self {
            meta,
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

fn embedder_path(share_dir: &Path, meta: &ModelMeta) -> Result<PathBuf> {
    match meta.embedder_method.as_str() {
        "contentvec" => Ok(share_dir.join("vec-768-layer-12.onnx")),
        other => Err(Error::model(format!(
            "unsupported embedder_method `{other}`"
        ))),
    }
}

fn load_index(model_dir: &Path, meta: &ModelMeta, params: &Params) -> Result<Option<IvfFlatIndex>> {
    match &meta.index_path {
        Some(rel) if params.index_rate > 0.0 => {
            let idx = IvfFlatIndex::load(&model_dir.join(rel))?;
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

fn load_graph(path: &Path, label: &str, seed: u64) -> Result<Graph> {
    if !path.is_file() {
        return Err(Error::model(format!(
            "{label} model missing: {}",
            path.display()
        )));
    }
    Graph::from_file(path, seed)
}
