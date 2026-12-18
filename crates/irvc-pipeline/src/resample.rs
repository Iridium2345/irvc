//! Windowed-sinc (Kaiser) resampler for offline and realtime sample-rate conversion.
//!
//! The filter weights only depend on `(in_sr, out_sr)` and the fractional
//! phase of each output position. Rows of weights (window × sinc and their
//! normaliser) are cached per phase in a process-local table per sample-rate
//! pair and reused across calls; the output accumulation keeps the original
//! order so results are bitwise identical to computing the weights inline.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use irvc_core::{Error, Result};

const HALF_WIDTH_BASE: usize = 32;
const KAISER_BETA: f64 = 10.0;
const CUTOFF_SCALE: f64 = 0.96;
/// Sample-rate pairs kept in the process-local table cache.
const MAX_TABLES: usize = 8;
/// Phase rows kept per sample-rate pair; least-recently-used rows are evicted
/// beyond this.
pub const MAX_PHASE_ROWS: usize = 4096;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half = x / 2.0;
    for k in 1..=25 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Weight row of one fractional phase: the filter weights and their sum.
struct Row {
    w: Vec<f64>,
    wsum: f64,
}

/// Filter weights of one `(in_sr, out_sr)` pair; rows are filled on demand.
struct ResampleTable {
    half: usize,
    fc: f64,
    window: Vec<f64>,
    rows: Mutex<Rows>,
}

/// Phase rows of one table, evicted least-recently-used past the cap.
#[derive(Default)]
struct Rows {
    map: HashMap<u64, Entry>,
    tick: u64,
    builds: usize,
}

struct Entry {
    row: Arc<Row>,
    tick: u64,
}

impl Rows {
    fn touch(&mut self, key: u64) -> Option<Arc<Row>> {
        self.tick += 1;
        let tick = self.tick;
        let e = self.map.get_mut(&key)?;
        e.tick = tick;
        Some(Arc::clone(&e.row))
    }

    fn insert(&mut self, key: u64, row: Arc<Row>) {
        self.tick += 1;
        let tick = self.tick;
        self.map.insert(key, Entry { row, tick });
        self.builds += 1;
        while self.map.len() > MAX_PHASE_ROWS {
            let victim = self.map.iter().min_by_key(|(_, e)| e.tick).map(|(k, _)| *k);
            let Some(victim) = victim else {
                break;
            };
            self.map.remove(&victim);
        }
    }
}

impl ResampleTable {
    fn build(in_sr: u32, out_sr: u32) -> Self {
        let ratio = out_sr as f64 / in_sr as f64;
        let scale = if ratio < 1.0 { 1.0 / ratio } else { 1.0 };
        let half = ((HALF_WIDTH_BASE as f64) * scale).ceil() as usize;
        let fc = 0.5 * ratio.min(1.0) * CUTOFF_SCALE;
        let norm = bessel_i0(KAISER_BETA);
        let mut window = vec![0.0f64; 2 * half + 1];
        for (k, w) in window.iter_mut().enumerate() {
            let x = (k as f64 - half as f64) / half as f64;
            let arg = (1.0 - x * x).max(0.0).sqrt();
            *w = bessel_i0(KAISER_BETA * arg) / norm;
        }
        Self {
            half,
            fc,
            window,
            rows: Mutex::new(Rows::default()),
        }
    }

    fn row(&self, frac: f64) -> Arc<Row> {
        let key = frac.to_bits();
        if let Some(r) = lock(&self.rows).touch(key) {
            return r;
        }
        let mut w = Vec::with_capacity(self.window.len());
        let mut wsum = 0.0f64;
        for (j, &wj) in self.window.iter().enumerate() {
            let k = j as isize - self.half as isize;
            let v = wj * 2.0 * self.fc * sinc(2.0 * self.fc * (k as f64 - frac));
            w.push(v);
            wsum += v;
        }
        let row = Arc::new(Row { w, wsum });
        let mut rows = lock(&self.rows);
        if let Some(existing) = rows.touch(key) {
            return existing;
        }
        rows.insert(key, Arc::clone(&row));
        row
    }
}

type Tables = Vec<((u32, u32), Arc<ResampleTable>)>;

static TABLES: OnceLock<Mutex<Tables>> = OnceLock::new();

// No invariant can be broken by a panic here: table entries are immutable
// once built, so a poisoned lock is recovered.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn table_for(in_sr: u32, out_sr: u32) -> Arc<ResampleTable> {
    let mut tables = lock(TABLES.get_or_init(|| Mutex::new(Vec::new())));
    if let Some((_, t)) = tables.iter().find(|(k, _)| *k == (in_sr, out_sr)) {
        return Arc::clone(t);
    }
    let t = Arc::new(ResampleTable::build(in_sr, out_sr));
    tables.push(((in_sr, out_sr), Arc::clone(&t)));
    while tables.len() > MAX_TABLES {
        tables.remove(0);
    }
    t
}

/// Number of cached phase rows for a sample-rate pair, if the pair is cached.
pub fn cached_phase_rows(in_sr: u32, out_sr: u32) -> Option<usize> {
    let tables = lock(TABLES.get_or_init(|| Mutex::new(Vec::new())));
    let (_, t) = tables.iter().find(|(k, _)| *k == (in_sr, out_sr))?;
    let n = lock(&t.rows).map.len();
    Some(n)
}

/// Number of phase rows built for a sample-rate pair since its table was
/// created (misses), used to observe cache reuse.
pub fn cached_phase_builds(in_sr: u32, out_sr: u32) -> Option<usize> {
    let tables = lock(TABLES.get_or_init(|| Mutex::new(Vec::new())));
    let (_, t) = tables.iter().find(|(k, _)| *k == (in_sr, out_sr))?;
    let n = lock(&t.rows).builds;
    Some(n)
}

/// Number of sample-rate pairs currently cached.
pub fn cached_pair_count() -> usize {
    lock(TABLES.get_or_init(|| Mutex::new(Vec::new()))).len()
}

/// Drop every cached resample table.
pub(crate) fn clear_tables() {
    lock(TABLES.get_or_init(|| Mutex::new(Vec::new()))).clear();
}

/// Number of output samples for `resample`.
pub fn output_len(n_in: usize, in_sr: u32, out_sr: u32) -> usize {
    ((n_in as f64) * (out_sr as f64) / (in_sr as f64)).round() as usize
}

/// Resample mono audio with a Kaiser-windowed sinc kernel.
pub fn resample(input: &[f32], in_sr: u32, out_sr: u32) -> Result<Vec<f32>> {
    if in_sr == 0 || out_sr == 0 {
        return Err(Error::params("resample: sample rate must be > 0"));
    }
    if in_sr == out_sr {
        return Ok(input.to_vec());
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let ratio = out_sr as f64 / in_sr as f64;
    let table = table_for(in_sr, out_sr);
    let n_out = output_len(input.len(), in_sr, out_sr);
    let n_in = input.len();
    let mut fracs: Vec<f64> = Vec::with_capacity(n_out);
    for n in 0..n_out {
        let t = n as f64 / ratio;
        fracs.push(t - t.floor());
    }
    let rows: Vec<Arc<Row>> = fracs.iter().map(|&f| table.row(f)).collect();
    let half = table.half as isize;
    let mut out = Vec::with_capacity(n_out);
    for (n, row) in rows.iter().enumerate() {
        let t = n as f64 / ratio;
        let center = t.floor() as isize;
        let mut sum = 0.0f64;
        for (j, &w) in row.w.iter().enumerate() {
            let i = (center + j as isize - half).clamp(0, n_in as isize - 1) as usize;
            sum += input[i] as f64 * w;
        }
        out.push((sum / row.wsum) as f32);
    }
    Ok(out)
}
