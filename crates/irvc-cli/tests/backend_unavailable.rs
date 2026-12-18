//! CLI explicit-error contract when no Vulkan device is available.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/golden")
        .join(name)
}

fn run_without_vulkan(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_irvc-v2"))
        .args(args)
        .env("VK_DRIVER_FILES", "/nonexistent/irvc-no-icd.json")
        .env("VK_ICD_FILENAMES", "/nonexistent/irvc-no-icd.json")
        .output()
        .expect("spawn irvc-v2")
}

fn convert_args(backend: &str, output: &str) -> Vec<String> {
    vec![
        "convert".into(),
        "--input".into(),
        fixture("test_input.wav").display().to_string(),
        "--output".into(),
        output.into(),
        "--model-dir".into(),
        "/nonexistent/model-dir".into(),
        "--share-dir".into(),
        "/nonexistent/share-dir".into(),
        "--config".into(),
        fixture("../../irvc-v2.toml").display().to_string(),
        "--backend".into(),
        backend.into(),
    ]
}

fn assert_explicit_vulkan_error(out: &Output) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stderr: {stderr}");
    assert!(
        stderr.contains("error: backend:") && stderr.contains("vulkan"),
        "expected explicit vulkan backend error, got: {stderr}"
    );
    assert!(
        !stderr.contains("model:"),
        "backend check must fail before model loading: {stderr}"
    );
    assert!(
        !stdout.contains("ok:"),
        "must not report success, got: {stdout}"
    );
}

#[test]
fn convert_vulkan_unavailable_fails_explicitly() {
    let out_path = std::env::temp_dir().join("irvc_v2_unavailable_vulkan.wav");
    let _ = std::fs::remove_file(&out_path);
    let args = convert_args("vulkan", &out_path.display().to_string());
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run_without_vulkan(&refs);
    assert_explicit_vulkan_error(&out);
    assert!(!out_path.exists(), "failed convert must not write output");
}

#[test]
fn convert_hybrid_unavailable_fails_explicitly() {
    let out_path = std::env::temp_dir().join("irvc_v2_unavailable_hybrid.wav");
    let _ = std::fs::remove_file(&out_path);
    let args = convert_args("hybrid", &out_path.display().to_string());
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run_without_vulkan(&refs);
    assert_explicit_vulkan_error(&out);
    assert!(!out_path.exists(), "failed convert must not write output");
}

#[test]
fn bench_vulkan_unavailable_fails_explicitly() {
    let out = run_without_vulkan(&[
        "bench",
        "--model-dir",
        "/nonexistent/model-dir",
        "--share-dir",
        "/nonexistent/share-dir",
        "--backend",
        "vulkan",
    ]);
    assert_explicit_vulkan_error(&out);
}

#[test]
fn auto_logs_cpu_selection_when_vulkan_unavailable() {
    let out_path = std::env::temp_dir().join("irvc_v2_unavailable_auto.wav");
    let _ = std::fs::remove_file(&out_path);
    let args = convert_args("auto", &out_path.display().to_string());
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run_without_vulkan(&refs);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("auto: vulkan unavailable") && stderr.contains("selecting cpu"),
        "auto must log the cpu selection: {stderr}"
    );
    assert!(
        !stderr.contains("error: backend:"),
        "auto fallback must not surface a backend error: {stderr}"
    );
    assert!(
        stderr.contains("error:"),
        "missing model dir must still fail explicitly: {stderr}"
    );
    assert_ne!(out.status.code(), Some(0), "stderr: {stderr}");
}
