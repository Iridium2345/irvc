//! Node attribute accessors over `irvc-onnx` attribute values.

use std::collections::HashMap;

use irvc_core::{Error, Result};
use irvc_onnx::{AttrValue, NodeProto, TensorProto};

/// Attribute lookup table built from a parsed ONNX node.
#[derive(Debug, Clone, Default)]
pub struct AttrMap {
    map: HashMap<String, AttrValue>,
}

impl AttrMap {
    pub fn from_node(node: &NodeProto) -> Self {
        let mut map = HashMap::new();
        for a in &node.attributes {
            map.insert(a.name.clone(), a.value.clone());
        }
        Self { map }
    }

    pub fn int(&self, name: &str) -> Option<i64> {
        match self.map.get(name) {
            Some(AttrValue::Int(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn ints(&self, name: &str) -> Option<Vec<i64>> {
        match self.map.get(name) {
            Some(AttrValue::Ints(v)) => Some(v.clone()),
            _ => None,
        }
    }

    pub fn float(&self, name: &str) -> Option<f32> {
        match self.map.get(name) {
            Some(AttrValue::Float(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn string(&self, name: &str) -> Option<String> {
        match self.map.get(name) {
            Some(AttrValue::String(v)) => Some(String::from_utf8_lossy(v).into_owned()),
            _ => None,
        }
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorProto> {
        match self.map.get(name) {
            Some(AttrValue::Tensor(t)) => Some(t),
            _ => None,
        }
    }

    pub fn int_or(&self, name: &str, default: i64) -> i64 {
        self.int(name).unwrap_or(default)
    }

    pub fn float_or(&self, name: &str, default: f32) -> f32 {
        self.float(name).unwrap_or(default)
    }

    pub fn required_ints(&self, name: &str, op: &str) -> Result<Vec<i64>> {
        self.ints(name)
            .ok_or_else(|| Error::inference(format!("{op}: missing ints attribute `{name}`")))
    }
}
