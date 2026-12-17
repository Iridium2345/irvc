//! Minimal `model.toml` reader (flat top-level keys only).

use std::path::Path;

use irvc_core::{Error, Result};

/// Model package metadata from `model.toml` (flat top-level keys only).
#[derive(Debug, Clone)]
pub struct ModelMeta {
    pub name: String,
    pub sample_rate: u32,
    pub feature_dim: usize,
    pub model_path: String,
    pub index_path: Option<String>,
    pub embedder_method: String,
    pub f0_method: String,
}

impl ModelMeta {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
        Self::from_toml(&text)
    }

    pub fn from_toml(text: &str) -> Result<Self> {
        let top = parse_top_level(text)?;
        let get = |key: &str| top.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        let req = |key: &str| -> Result<&str> {
            get(key).ok_or_else(|| Error::model(format!("model.toml missing `{key}`")))
        };
        let name = req("name")?.to_string();
        let sample_rate: u32 = req("sample_rate")?
            .parse()
            .map_err(|_| Error::model("model.toml `sample_rate` is not an integer"))?;
        let feature_dim: usize = get("feature_dim")
            .unwrap_or("768")
            .parse()
            .map_err(|_| Error::model("model.toml `feature_dim` is not an integer"))?;
        let model_path = req("model_path")?.to_string();
        let index_path = parse_index_path(get("index_path"))?;
        let embedder_method = get("embedder_method").unwrap_or("contentvec").to_string();
        let f0_method = get("f0_method").unwrap_or("rmvpe").to_string();
        Ok(Self {
            name,
            sample_rate,
            feature_dim,
            model_path,
            index_path,
            embedder_method,
            f0_method,
        })
    }
}

fn parse_top_level(text: &str) -> Result<Vec<(String, String)>> {
    let mut top = Vec::new();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with('[') {
            if line.starts_with('[') {
                break; // only top-level keys are used
            }
            continue;
        }
        let (k, v) = line
            .split_once('=')
            .ok_or_else(|| Error::parse(format!("model.toml: bad line `{line}`")))?;
        let key = k.trim().to_string();
        let mut val = v.trim().to_string();
        if val.starts_with('"') && val.ends_with('"') && val.len() >= 2 {
            val = val[1..val.len() - 1].to_string();
        }
        top.push((key, val));
    }
    Ok(top)
}

fn parse_index_path(raw: Option<&str>) -> Result<Option<String>> {
    match raw {
        None => Ok(None),
        Some("") => Err(Error::model(
            "model.toml `index_path = \"\"` is invalid; omit the field for no index",
        )),
        Some(v) => Ok(Some(v.to_string())),
    }
}
