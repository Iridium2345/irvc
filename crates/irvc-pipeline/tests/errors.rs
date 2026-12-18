//! Explicit-error contract tests (no models required).

use irvc_core::Error;
use irvc_pipeline::config::Params;
use irvc_pipeline::pipeline::OfflinePipeline;
use irvc_pipeline::wav;

#[test]
fn missing_params_file_is_io_error() {
    let err = Params::from_file(std::path::Path::new("/nonexistent/irvc-v2.toml")).unwrap_err();
    assert!(
        matches!(err, Error::Io(_)),
        "expected Io error, got {err:?}"
    );
}

#[test]
fn bad_config_is_parse_error() {
    let dir = std::env::temp_dir().join("irvc_v2_errors_test");
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let path = dir.join("bad_config.toml");
    std::fs::write(&path, "not a config line").expect("write");
    let err = Params::from_file(&path).unwrap_err();
    assert!(
        matches!(err, Error::Parse(_)),
        "expected Parse error, got {err:?}"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn missing_model_dir_fails_load() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden");
    let params = Params::from_file(&irvc_pipeline::config_path()).expect("config");
    let err = OfflinePipeline::load(
        std::path::Path::new("/nonexistent/model-dir"),
        std::path::Path::new("/nonexistent/share-dir"),
        &fixtures,
        params,
    )
    .err()
    .expect("loading missing model dir must fail");
    assert!(
        matches!(err, Error::Io(_) | Error::Model(_)),
        "unexpected error {err:?}"
    );
}

#[test]
fn missing_wav_is_io_error() {
    let err = wav::read_wav(std::path::Path::new("/nonexistent/in.wav")).unwrap_err();
    assert!(
        matches!(err, Error::Io(_)),
        "expected Io error, got {err:?}"
    );
}
