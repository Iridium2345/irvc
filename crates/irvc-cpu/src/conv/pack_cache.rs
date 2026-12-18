//! Cache of packed ConvTranspose weights.
//!
//! Transposed conv kernels repack the raw `[cin, cout, kh, kw]` weights into a
//! layout their dense product reads (per phase for 2D). The packed form only
//! depends on the weight values and the geometry, so it is cached per process
//! and reused across calls. `PackKey::ptr` is only a bucket hint: a hit also
//! requires the geometry to match and the entry's copy of the source weights
//! to be bitwise equal, so an address reused by another allocation can never
//! return stale weights. Entries hold a copy of the source weights and are
//! evicted oldest-first past both the entry and the float budget.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Maximum number of packed-weight entries.
const MAX_ENTRIES: usize = 32;
/// Maximum total floats across the source copies of all entries.
const MAX_SOURCE_FLOATS: usize = 8 << 20;

/// Identity of one packed-weight request.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PackKey {
    ptr: usize,
    len: usize,
    kind: u8,
    dims: [usize; 10],
}

impl PackKey {
    /// Build a key for `src` with a caller-specific `kind` and geometry `dims`.
    pub fn new(kind: u8, src: &[f32], dims: [usize; 10]) -> Self {
        Self {
            ptr: src.as_ptr() as usize,
            len: src.len(),
            kind,
            dims,
        }
    }
}

struct Entry {
    key: PackKey,
    src: Vec<f32>,
    packed: Arc<Vec<f32>>,
}

static CACHE: OnceLock<Mutex<Vec<Entry>>> = OnceLock::new();
static BUILDS: AtomicUsize = AtomicUsize::new(0);
static HITS: AtomicUsize = AtomicUsize::new(0);

/// Packed-weight cache counters since the last [`clear`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub builds: usize,
    pub hits: usize,
}

/// Counter snapshot of the packed-weight cache.
pub fn stats() -> Stats {
    Stats {
        builds: BUILDS.load(Ordering::Relaxed),
        hits: HITS.load(Ordering::Relaxed),
    }
}

// Entries are immutable once inserted, so a poisoned lock is recovered rather
// than propagated.
fn lock(m: &Mutex<Vec<Entry>>) -> MutexGuard<'_, Vec<Entry>> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn cache() -> &'static Mutex<Vec<Entry>> {
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Drop all packed weights and reset the counters.
pub fn clear() {
    lock(cache()).clear();
    BUILDS.store(0, Ordering::Relaxed);
    HITS.store(0, Ordering::Relaxed);
}

/// Packed weights for `key`: reuse a cached entry whose geometry and source
/// weights match, otherwise run `build` and store the result.
pub fn get_or_pack(key: PackKey, src: &[f32], build: impl FnOnce() -> Vec<f32>) -> Arc<Vec<f32>> {
    {
        let entries = lock(cache());
        if let Some(e) = entries
            .iter()
            .find(|e| e.key == key && e.src.as_slice() == src)
        {
            HITS.fetch_add(1, Ordering::Relaxed);
            return Arc::clone(&e.packed);
        }
    }
    let packed = Arc::new(build());
    BUILDS.fetch_add(1, Ordering::Relaxed);
    let mut entries = lock(cache());
    if let Some(pos) = entries.iter().position(|e| e.key == key) {
        entries.remove(pos);
    }
    entries.push(Entry {
        key,
        src: src.to_vec(),
        packed: Arc::clone(&packed),
    });
    while entries.len() > MAX_ENTRIES
        || (entries.len() > 1
            && entries
                .iter()
                .map(|e| e.src.len())
                .sum::<usize>()
                .saturating_mul(2)
                > MAX_SOURCE_FLOATS * 2)
    {
        entries.remove(0);
    }
    packed
}
