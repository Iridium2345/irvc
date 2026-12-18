//! Process-local cache of loaded model artefacts (graphs, index, metadata, mel basis).
//!
//! Entries are keyed by the file's canonical path, size and modification time
//! (graphs additionally by their RNG seed). A changed file therefore misses the
//! cache and reloads. The lock only guards the tables; file IO and parsing run
//! outside it. Each table keeps at most a fixed number of entries and drops the
//! oldest insertion once full.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::UNIX_EPOCH;

use irvc_core::{Error, Result};
use irvc_graph::Graph;

use crate::config::ModelMeta;
use crate::index::IvfFlatIndex;
use crate::mel;

pub(crate) const MAX_GRAPHS: usize = 8;
pub(crate) const MAX_INDEXES: usize = 2;
pub(crate) const MAX_METAS: usize = 8;
pub(crate) const MAX_BASES: usize = 4;

/// File identity of a cached artefact.
#[derive(Clone, PartialEq, Eq)]
struct Stamp {
    path: PathBuf,
    len: u64,
    mtime_ns: Option<u128>,
}

impl Stamp {
    fn of(path: &Path) -> Result<Self> {
        let canon = std::fs::canonicalize(path)
            .map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
        let md = std::fs::metadata(&canon)
            .map_err(|e| Error::io(format!("{}: {e}", canon.display())))?;
        let mtime_ns = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos());
        Ok(Self {
            path: canon,
            len: md.len(),
            mtime_ns,
        })
    }
}

#[derive(Clone, PartialEq, Eq)]
struct GraphKey {
    stamp: Stamp,
    seed: u64,
}

/// Insertion-ordered table with a fixed capacity: full tables drop the oldest entry.
struct Table<K, V> {
    entries: Vec<(K, Arc<V>)>,
    cap: usize,
}

impl<K: PartialEq, V> Table<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            entries: Vec::new(),
            cap,
        }
    }

    fn get(&self, key: &K) -> Option<Arc<V>> {
        self.entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| Arc::clone(v))
    }

    fn insert(&mut self, key: K, value: Arc<V>) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        self.entries.push((key, value));
        while self.entries.len() > self.cap {
            self.entries.remove(0);
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

// No table guards an invariant a panic could break: entries are immutable
// `Arc` values, so a poisoned lock is recovered rather than propagated.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

static GRAPHS: OnceLock<Mutex<Table<GraphKey, Graph>>> = OnceLock::new();
static INDEXES: OnceLock<Mutex<Table<Stamp, IvfFlatIndex>>> = OnceLock::new();
static METAS: OnceLock<Mutex<Table<Stamp, ModelMeta>>> = OnceLock::new();
static BASES: OnceLock<Mutex<Table<Stamp, Vec<f32>>>> = OnceLock::new();

fn graphs() -> &'static Mutex<Table<GraphKey, Graph>> {
    GRAPHS.get_or_init(|| Mutex::new(Table::new(MAX_GRAPHS)))
}

fn indexes() -> &'static Mutex<Table<Stamp, IvfFlatIndex>> {
    INDEXES.get_or_init(|| Mutex::new(Table::new(MAX_INDEXES)))
}

fn metas() -> &'static Mutex<Table<Stamp, ModelMeta>> {
    METAS.get_or_init(|| Mutex::new(Table::new(MAX_METAS)))
}

fn bases() -> &'static Mutex<Table<Stamp, Vec<f32>>> {
    BASES.get_or_init(|| Mutex::new(Table::new(MAX_BASES)))
}

/// Cached graph for `path` at RNG `seed`; loads on miss. A path whose file
/// stamp cannot be taken is an explicit IO error, not a cache bypass.
pub fn cached_graph(path: &Path, seed: u64) -> Result<Arc<Graph>> {
    let stamp = Stamp::of(path)?;
    let key = GraphKey { stamp, seed };
    if let Some(g) = lock(graphs()).get(&key) {
        return Ok(g);
    }
    let g = Arc::new(Graph::from_file(path, seed)?);
    lock(graphs()).insert(key, Arc::clone(&g));
    Ok(g)
}

/// Cached Faiss index for `path`.
pub fn cached_index(path: &Path) -> Result<Arc<IvfFlatIndex>> {
    let stamp = Stamp::of(path)?;
    if let Some(i) = lock(indexes()).get(&stamp) {
        return Ok(i);
    }
    let i = Arc::new(IvfFlatIndex::load(path)?);
    lock(indexes()).insert(stamp, Arc::clone(&i));
    Ok(i)
}

/// Cached model metadata for `path`.
pub fn cached_meta(path: &Path) -> Result<Arc<ModelMeta>> {
    let stamp = Stamp::of(path)?;
    if let Some(m) = lock(metas()).get(&stamp) {
        return Ok(m);
    }
    let m = Arc::new(ModelMeta::from_file(path)?);
    lock(metas()).insert(stamp, Arc::clone(&m));
    Ok(m)
}

/// Cached HTK mel filterbank for `path`.
pub fn cached_basis(path: &Path) -> Result<Arc<Vec<f32>>> {
    let stamp = Stamp::of(path)?;
    if let Some(b) = lock(bases()).get(&stamp) {
        return Ok(b);
    }
    let b = Arc::new(mel::load_basis(path)?);
    lock(bases()).insert(stamp, Arc::clone(&b));
    Ok(b)
}

/// Drop every process-local cached artefact and derived table.
pub fn clear() {
    lock(graphs()).clear();
    lock(indexes()).clear();
    lock(metas()).clear();
    lock(bases()).clear();
    crate::resample::clear_tables();
    irvc_cpu::conv::clear_pack_cache();
}
