//! Flat TOML reader shared by the inference config and `model.toml`.

use std::path::Path;

use irvc_core::{Error, Result};

/// One scalar value of a flat TOML document.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl Value {
    fn type_name(&self) -> &'static str {
        match self {
            Self::Str(_) => "string",
            Self::Int(_) => "integer",
            Self::Float(_) => "float",
            Self::Bool(_) => "boolean",
        }
    }
}

/// Parse a flat inference config: `key = value` scalars only. Table headers,
/// duplicate keys and non-finite floats are rejected with an explicit error.
pub(crate) fn parse_flat(text: &str) -> Result<Vec<(String, Value)>> {
    let mut out: Vec<(String, Value)> = Vec::new();
    for raw in text.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            return Err(Error::params(format!(
                "config: tables are not supported (`{line}`); use flat `key = value` lines"
            )));
        }
        let (key, value) = parse_line(line)?;
        if out.iter().any(|(k, _)| *k == key) {
            return Err(Error::params(format!("config: duplicate key `{key}`")));
        }
        out.push((key, value));
    }
    Ok(out)
}

/// Parse the top-level scalar keys of a `model.toml` (`[table]` starts are
/// skipped along with everything after them, as only top-level keys are used).
pub(crate) fn parse_top_level(text: &str) -> Result<Vec<(String, Value)>> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            break;
        }
        out.push(parse_line(line)?);
    }
    Ok(out)
}

fn parse_line(line: &str) -> Result<(String, Value)> {
    let (k, v) = line
        .split_once('=')
        .ok_or_else(|| Error::parse(format!("config: bad line `{line}`")))?;
    let key = k.trim();
    if key.is_empty() {
        return Err(Error::parse(format!("config: empty key in `{line}`")));
    }
    Ok((key.to_string(), parse_value(v.trim(), key)?))
}

/// Strip a `#` comment outside of a quoted string.
fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    for (i, ch) in line.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '#' if !in_str => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_value(raw: &str, key: &str) -> Result<Value> {
    if let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Ok(Value::Str(inner.to_string()));
    }
    match raw {
        "true" => return Ok(Value::Bool(true)),
        "false" => return Ok(Value::Bool(false)),
        _ => {}
    }
    if let Ok(i) = raw.parse::<i64>() {
        return Ok(Value::Int(i));
    }
    if let Ok(f) = raw.parse::<f64>() {
        if !f.is_finite() {
            return Err(Error::params(format!(
                "config key `{key}`: non-finite float `{raw}`"
            )));
        }
        return Ok(Value::Float(f));
    }
    Err(Error::params(format!(
        "config key `{key}`: unreadable value `{raw}`"
    )))
}

impl Value {
    pub(crate) fn into_bool(self, key: &str) -> Result<bool> {
        match self {
            Self::Bool(v) => Ok(v),
            other => Err(Error::params(format!(
                "config key `{key}` expects a boolean, got {}",
                other.type_name()
            ))),
        }
    }

    pub(crate) fn into_i64(self, key: &str) -> Result<i64> {
        match self {
            Self::Int(v) => Ok(v),
            other => Err(Error::params(format!(
                "config key `{key}` expects an integer, got {}",
                other.type_name()
            ))),
        }
    }

    pub(crate) fn into_f32(self, key: &str) -> Result<f32> {
        match self {
            Self::Float(v) => Ok(v as f32),
            Self::Int(v) => Ok(v as f32),
            other => Err(Error::params(format!(
                "config key `{key}` expects a number, got {}",
                other.type_name()
            ))),
        }
    }

    pub(crate) fn into_string(self, key: &str) -> Result<String> {
        match self {
            Self::Str(v) => Ok(v),
            other => Err(Error::params(format!(
                "config key `{key}` expects a string, got {}",
                other.type_name()
            ))),
        }
    }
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
        let top = parse_top_level(text)?;
        let get = |key: &str| top.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone());
        let req_str = |key: &str| -> Result<String> {
            let v = get(key).ok_or_else(|| Error::model(format!("model.toml missing `{key}`")))?;
            v.into_string(key)
                .map_err(|e| Error::model(format!("model.toml: {e}")))
        };
        let name = req_str("name")?;
        let sample_rate = to_u32(required(&get, "sample_rate")?, "sample_rate")?;
        let feature_dim = match get("feature_dim") {
            Some(v) => to_u32(v, "feature_dim")? as usize,
            None => 768,
        };
        let model_path = req_str("model_path")?;
        let index_path = match get("index_path") {
            None => None,
            Some(Value::Str(s)) if s.is_empty() => {
                return Err(Error::model(
                    "model.toml `index_path = \"\"` is invalid; omit the field for no index",
                ));
            }
            Some(Value::Str(s)) => Some(s),
            Some(_) => return Err(Error::model("model.toml `index_path` must be a string")),
        };
        let embedder_method = match get("embedder_method") {
            Some(v) => v
                .into_string("embedder_method")
                .map_err(|e| Error::model(format!("model.toml: {e}")))?,
            None => "contentvec".to_string(),
        };
        let f0_method = match get("f0_method") {
            Some(v) => v
                .into_string("f0_method")
                .map_err(|e| Error::model(format!("model.toml: {e}")))?,
            None => "rmvpe".to_string(),
        };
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

fn required(get: &impl Fn(&str) -> Option<Value>, key: &str) -> Result<Value> {
    get(key).ok_or_else(|| Error::model(format!("model.toml missing `{key}`")))
}

fn to_u32(v: Value, key: &str) -> Result<u32> {
    let n = v
        .into_i64(key)
        .map_err(|e| Error::model(format!("model.toml: {e}")))?;
    u32::try_from(n).map_err(|_| Error::model(format!("model.toml `{key}` out of range")))
}
