//! Offline parameters (`params.json`) and model metadata (`model.toml`) parsing.

use std::path::Path;

use irvc_core::{Error, Result};

/// Offline conversion parameters (fixtures/golden/params.json schema).
#[derive(Debug, Clone)]
pub struct Params {
    pub pitch: i32,
    pub index_rate: f32,
    pub f0_method: String,
    pub sample_rate: u32,
    pub protect: f32,
    pub rms_mix_rate: f32,
    pub filter_radius: usize,
    pub rnd_seed: u64,
}

impl Params {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let map = parse_flat_json(text)?;
        let get = |key: &str| -> Result<&str> {
            map.iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .ok_or_else(|| Error::params(format!("params missing key `{key}`")))
        };
        let pitch: i32 = get("pitch")?
            .parse()
            .map_err(|_| Error::params("params `pitch` is not an integer"))?;
        let index_rate = parse_f32(get("index_rate")?, "index_rate")?;
        let sample_rate: u32 = get("sample_rate")?
            .parse()
            .map_err(|_| Error::params("params `sample_rate` is not an integer"))?;
        let protect = parse_f32(get("protect")?, "protect")?;
        let rms_mix_rate = parse_f32(get("rms_mix_rate")?, "rms_mix_rate")?;
        let filter_radius: usize = get("filter_radius")?
            .parse()
            .map_err(|_| Error::params("params `filter_radius` is not an integer"))?;
        let rnd_seed: u64 = get("rnd_seed")?
            .parse()
            .map_err(|_| Error::params("params `rnd_seed` is not an integer"))?;
        let f0_method = get("f0_method")?.to_string();
        Self::validate(index_rate, protect, rms_mix_rate, filter_radius, &f0_method)?;
        Ok(Self {
            pitch,
            index_rate,
            f0_method,
            sample_rate,
            protect,
            rms_mix_rate,
            filter_radius,
            rnd_seed,
        })
    }

    pub fn validate_config(&self) -> Result<()> {
        Self::validate(
            self.index_rate,
            self.protect,
            self.rms_mix_rate,
            self.filter_radius,
            &self.f0_method,
        )
    }

    fn validate(
        index_rate: f32,
        protect: f32,
        rms_mix_rate: f32,
        filter_radius: usize,
        f0_method: &str,
    ) -> Result<()> {
        if !(0.0..=1.0).contains(&index_rate) {
            return Err(Error::params(format!(
                "index_rate {index_rate} out of [0,1]"
            )));
        }
        if !(0.0..=1.0).contains(&protect) {
            return Err(Error::params(format!("protect {protect} out of [0,1]")));
        }
        if !(0.0..=1.0).contains(&rms_mix_rate) {
            return Err(Error::params(format!(
                "rms_mix_rate {rms_mix_rate} out of [0,1]"
            )));
        }
        if filter_radius >= 3 && filter_radius.is_multiple_of(2) {
            return Err(Error::params(format!(
                "filter_radius {filter_radius} must be odd when >= 3"
            )));
        }
        if f0_method != "rmvpe" {
            return Err(Error::params(format!(
                "unsupported f0_method `{f0_method}` (only rmvpe)"
            )));
        }
        Ok(())
    }
}

fn parse_f32(s: &str, key: &str) -> Result<f32> {
    s.parse::<f32>()
        .map_err(|_| Error::params(format!("params `{key}` is not a number")))
}

/// Parse a flat JSON object with string keys and primitive values.
fn parse_flat_json(text: &str) -> Result<Vec<(String, String)>> {
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut out = Vec::new();
    skip_ws(bytes, &mut pos);
    expect(bytes, &mut pos, b'{')?;
    loop {
        skip_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b'}' {
            break;
        }
        let key = parse_json_string(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        expect(bytes, &mut pos, b':')?;
        skip_ws(bytes, &mut pos);
        let val = if pos < bytes.len() && bytes[pos] == b'"' {
            parse_json_string(bytes, &mut pos)?
        } else {
            let start = pos;
            while pos < bytes.len()
                && !matches!(bytes[pos], b',' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
            {
                pos += 1;
            }
            String::from_utf8_lossy(&bytes[start..pos]).into_owned()
        };
        out.push((key, val));
        skip_ws(bytes, &mut pos);
        if pos < bytes.len() && bytes[pos] == b',' {
            pos += 1;
        }
    }
    Ok(out)
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\n' | b'\r' | b'\t') {
        *pos += 1;
    }
}

fn expect(bytes: &[u8], pos: &mut usize, ch: u8) -> Result<()> {
    if bytes.get(*pos) != Some(&ch) {
        return Err(Error::parse(format!(
            "json: expected `{}` at byte {pos}",
            ch as char
        )));
    }
    *pos += 1;
    Ok(())
}

fn parse_json_string(bytes: &[u8], pos: &mut usize) -> Result<String> {
    expect(bytes, pos, b'"')?;
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos] != b'"' {
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return Err(Error::parse("json: unterminated string"));
    }
    let s = String::from_utf8_lossy(&bytes[start..*pos]).into_owned();
    *pos += 1;
    Ok(s)
}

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
        let index_path = match get("index_path") {
            None => None,
            Some("") => {
                return Err(Error::model(
                    "model.toml `index_path = \"\"` is invalid; omit the field for no index",
                ));
            }
            Some(v) => Some(v.to_string()),
        };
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
