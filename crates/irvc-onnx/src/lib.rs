//! Minimal ONNX protobuf reader (graph topology + initializer weights).

pub mod proto;
pub mod wire;

pub use proto::{
    AttrValue, AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto,
    parse_model,
};

use irvc_core::{Error, Result};

/// Read and parse an `.onnx` file from disk.
pub fn load_file(path: &std::path::Path) -> Result<ModelProto> {
    let bytes = std::fs::read(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
    parse_model(&bytes)
}
