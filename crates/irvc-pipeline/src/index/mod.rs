//! Faiss `IndexIVFFlat` (fourcc `IwFl`) reader and hubert-feature blend.

mod cursor;
mod parse;
mod search;

use std::path::Path;

use irvc_core::{Error, Result};

/// In-memory flat-quantizer IVFFlat index (L2 metric, fp32 vectors).
pub struct IvfFlatIndex {
    pub d: usize,
    pub ntotal: usize,
    pub nlist: usize,
    pub nprobe: usize,
    pub metric: i32,
    quantizer: Vec<f32>,
    rows: Vec<f32>,
    ids: Vec<i64>,
    id_to_row: Vec<i64>,
    list_offsets: Vec<usize>,
}

impl IvfFlatIndex {
    pub fn load(path: &Path) -> Result<Self> {
        let data =
            std::fs::read(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
        Self::parse(&data)
    }
}
