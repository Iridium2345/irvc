//! Process-local artefact cache contract tests (red tests for the cache spec).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use irvc_core::Error;
use irvc_pipeline::pipeline::{cached_basis, cached_graph, cached_meta, clear_caches};
use irvc_pipeline::{fixtures_dir, model_dir, require, share_dir};

static CACHE_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("irvc_v2_cache_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("tmp dir");
    d
}

fn copy_basis(dst: &Path) {
    std::fs::copy(fixtures_dir().join("mel_basis_htk.npy"), dst).expect("copy basis");
}

fn meta_text(name: &str) -> String {
    format!(
        "name = \"{name}\"\nsample_rate = 40000\nfeature_dim = 768\nmodel_path = \"linxi.onnx\"\n"
    )
}

#[test]
fn basis_cache_reuses_loaded_object() {
    let _g = lock();
    clear_caches();
    let dir = tmp_dir("basis_reuse");
    let p = dir.join("basis.npy");
    copy_basis(&p);
    let a = cached_basis(&p).expect("first load");
    let b = cached_basis(&p).expect("second load");
    assert!(
        Arc::ptr_eq(&a, &b),
        "same file must reuse the cached basis object"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missing_file_is_an_explicit_io_error() {
    let _g = lock();
    clear_caches();
    let dir = tmp_dir("missing");
    let missing = dir.join("no_such.onnx");
    let err = match cached_graph(&missing, 42) {
        Ok(_) => panic!("missing graph must error"),
        Err(e) => e,
    };
    assert!(
        matches!(err, Error::Io(_)),
        "missing graph must be an IO error, got {err:?}"
    );
    let err = cached_meta(&dir.join("no_such.toml")).expect_err("missing meta must error");
    assert!(
        matches!(err, Error::Io(_)),
        "missing meta must be an IO error, got {err:?}"
    );
    let err = cached_basis(&dir.join("no_such.npy")).expect_err("missing basis must error");
    assert!(
        matches!(err, Error::Io(_)),
        "missing basis must be an IO error, got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn basis_cache_reloads_after_file_change() {
    let _g = lock();
    clear_caches();
    let dir = tmp_dir("basis_reload");
    let p = dir.join("basis.npy");
    copy_basis(&p);
    let a = cached_basis(&p).expect("first load");
    // Rewrite the last float and bump the modification time.
    let mut bytes = std::fs::read(&p).expect("read");
    let n = bytes.len();
    let new_val = 1234.5f32.to_le_bytes();
    bytes[n - 4..].copy_from_slice(&new_val);
    std::fs::write(&p, bytes).expect("write");
    let f = std::fs::File::options().write(true).open(&p).expect("open");
    f.set_modified(SystemTime::now() + Duration::from_secs(10))
        .expect("set mtime");
    drop(f);
    let b = cached_basis(&p).expect("reload");
    assert!(
        !Arc::ptr_eq(&a, &b),
        "changed file must load a fresh object"
    );
    assert_ne!(
        a[a.len() - 1],
        b[b.len() - 1],
        "content must be the new one"
    );
    assert_eq!(b[b.len() - 1], 1234.5);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn meta_cache_reuses_and_reloads() {
    let _g = lock();
    clear_caches();
    let dir = tmp_dir("meta");
    let p = dir.join("model.toml");
    std::fs::write(&p, meta_text("one")).expect("write meta");
    let a = cached_meta(&p).expect("first meta");
    let b = cached_meta(&p).expect("second meta");
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(a.name, "one");
    std::fs::write(&p, meta_text("two-longer")).expect("rewrite");
    let c = cached_meta(&p).expect("reload");
    assert!(!Arc::ptr_eq(&a, &c));
    assert_eq!(c.name, "two-longer");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cache_evicts_oldest_beyond_capacity() {
    let _g = lock();
    clear_caches();
    let dir = tmp_dir("evict");
    // Basis capacity is 4.
    let mut paths = Vec::new();
    for i in 0..5 {
        let p = dir.join(format!("b{i}.npy"));
        copy_basis(&p);
        paths.push(p);
    }
    let first = cached_basis(&paths[0]).expect("load 0");
    for p in &paths[1..] {
        let _ = cached_basis(p).expect("load rest");
    }
    let again = cached_basis(&paths[0]).expect("reload 0");
    assert!(
        !Arc::ptr_eq(&first, &again),
        "the oldest entry must have been evicted past capacity"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn clear_caches_forces_reload() {
    let _g = lock();
    clear_caches();
    let dir = tmp_dir("clear");
    let p = dir.join("basis.npy");
    copy_basis(&p);
    let a = cached_basis(&p).expect("load");
    clear_caches();
    let b = cached_basis(&p).expect("load after clear");
    assert!(!Arc::ptr_eq(&a, &b), "clear must drop the cached object");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn graph_cache_reuses_loaded_object() {
    let Some(genp) = require(&model_dir().join("linxi.onnx")) else {
        eprintln!("skip: generator model missing");
        return;
    };
    let _g = lock();
    clear_caches();
    let a = cached_graph(&genp, 42).expect("first graph load");
    let b = cached_graph(&genp, 42).expect("second graph load");
    assert!(Arc::ptr_eq(&a, &b), "same file+seed must reuse the graph");
    let c = cached_graph(&genp, 7).expect("other seed");
    assert!(
        !Arc::ptr_eq(&a, &c),
        "different rng seed must not share the graph"
    );
}

#[test]
fn graph_cache_reloads_after_file_change() {
    let Some(src) = require(&model_dir().join("linxi.onnx")) else {
        eprintln!("skip: generator model missing");
        return;
    };
    let _g = lock();
    clear_caches();
    let dir = tmp_dir("graph_reload");
    let p = dir.join("g.onnx");
    std::fs::copy(&src, &p).expect("copy model");
    let a = cached_graph(&p, 42).expect("first load");
    let f = std::fs::File::options().write(true).open(&p).expect("open");
    f.set_modified(SystemTime::now() + Duration::from_secs(5))
        .expect("set mtime");
    drop(f);
    let b = cached_graph(&p, 42).expect("reload");
    assert!(
        !Arc::ptr_eq(&a, &b),
        "touched model file must reload a fresh graph"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pipeline_load_reuses_cached_artifacts() {
    let genp = model_dir().join("linxi.onnx");
    let idx = model_dir().join("linxi.index");
    let cv = share_dir().join("vec-768-layer-12.onnx");
    let rmv = share_dir().join("rmvpe.onnx");
    if require(&genp).is_none()
        || require(&idx).is_none()
        || require(&cv).is_none()
        || require(&rmv).is_none()
    {
        eprintln!("skip: models or index missing");
        return;
    }
    let _g = lock();
    clear_caches();
    let params = irvc_pipeline::config::Params::from_file(&fixtures_dir().join("params.json"))
        .expect("params");
    let p1 = irvc_pipeline::pipeline::OfflinePipeline::load(
        &model_dir(),
        &share_dir(),
        &fixtures_dir(),
        params.clone(),
    )
    .expect("load 1");
    let p2 = irvc_pipeline::pipeline::OfflinePipeline::load(
        &model_dir(),
        &share_dir(),
        &fixtures_dir(),
        params,
    )
    .expect("load 2");
    assert!(Arc::ptr_eq(&p1.contentvec, &p2.contentvec));
    assert!(Arc::ptr_eq(&p1.rmvpe, &p2.rmvpe));
    assert!(Arc::ptr_eq(&p1.generator, &p2.generator));
    assert!(Arc::ptr_eq(&p1.mel_basis, &p2.mel_basis));
    match (&p1.index, &p2.index) {
        (Some(a), Some(b)) => assert!(Arc::ptr_eq(a, b)),
        (None, None) => {}
        _ => panic!("index presence differs between loads"),
    }
}
