//! Config contract of `irvc-v2-client`: options come from the shared flat
//! TOML (`client_*` keys, plus `sample_rate` / `rt_block_ms`), and the CLI
//! takes only `--config <toml>`.

use std::path::PathBuf;

use irvc_client::cli::{ClientOpts, parse_args};
use irvc_pipeline::config::Params;

fn parse(xs: &[&str]) -> irvc_core::Result<ClientOpts> {
    let v: Vec<String> = xs.iter().map(|s| s.to_string()).collect();
    parse_args(&v)
}

fn tmp_config(name: &str, text: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("irvc_client_cli_test");
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let path = dir.join(name);
    std::fs::write(&path, text).expect("write config");
    path
}

#[test]
fn defaults_come_from_params() {
    let p = Params::default();
    let o = ClientOpts::from_params(&p).expect("from defaults");
    assert_eq!(o.server, "127.0.0.1:17600");
    assert_eq!(o.capture.as_deref(), Some("@DEFAULT_SOURCE@"));
    assert_eq!(o.playback.as_deref(), Some("@DEFAULT_SINK@"));
    assert_eq!(o.sample_rate, 40000);
    assert_eq!(o.block_ms, 50);
    assert_eq!(o.dev_rate, 48000);
    assert_eq!(o.dev_block_ms, 20);
    assert!(o.input_wav.is_none());
    assert!(o.output_wav.is_none());
    assert!(o.duration_ms.is_none());
    assert_eq!(o.stream_id, 1);
    assert!((o.input_gain - 1.0).abs() < 1e-6);
}

#[test]
fn params_map_into_client_options() {
    let text = "sample_rate = 40000\n\
rt_block_ms = 40\n\
client_server = \"10.0.0.2:17600\"\n\
client_capture = \"alsa_input.usb\"\n\
client_playback = \"irvc_vout\"\n\
client_dev_rate = 44100\n\
client_dev_block_ms = 10\n\
client_input_wav = \"/tmp/in.wav\"\n\
client_output_wav = \"/tmp/out.wav\"\n\
client_duration_ms = 5000\n\
client_stream_id = 7\n\
client_input_gain = 3.5\n";
    let p = Params::from_toml(text).expect("parse");
    p.validate_config().expect("valid");
    let o = ClientOpts::from_params(&p).expect("map");
    assert_eq!(o.server, "10.0.0.2:17600");
    assert_eq!(o.capture.as_deref(), Some("alsa_input.usb"));
    assert_eq!(o.playback.as_deref(), Some("irvc_vout"));
    assert_eq!(o.sample_rate, 40000);
    assert_eq!(o.block_ms, 40);
    assert_eq!(o.dev_rate, 44100);
    assert_eq!(o.dev_block_ms, 10);
    assert_eq!(o.input_wav.unwrap().to_str(), Some("/tmp/in.wav"));
    assert_eq!(o.output_wav.unwrap().to_str(), Some("/tmp/out.wav"));
    assert_eq!(o.duration_ms, Some(5000));
    assert_eq!(o.stream_id, 7);
    assert!((o.input_gain - 3.5).abs() < 1e-6);
}

#[test]
fn empty_strings_and_zero_duration_map_to_none() {
    let text = "client_capture = \"\"\n\
client_playback = \"\"\n\
client_input_wav = \"\"\n\
client_output_wav = \"\"\n\
client_duration_ms = 0\n";
    let p = Params::from_toml(text).expect("parse");
    let o = ClientOpts::from_params(&p).expect("map");
    assert!(o.capture.is_none());
    assert!(o.playback.is_none());
    assert!(o.input_wav.is_none());
    assert!(o.output_wav.is_none());
    assert!(o.duration_ms.is_none());
}

#[test]
fn cli_reads_config_file() {
    let path = tmp_config(
        "cli_ok.toml",
        "client_server = \"127.0.0.1:19999\"\n\
client_playback = \"irvc_vout\"\n\
client_dev_rate = 44100\n",
    );
    let o = parse(&["--config", path.to_str().unwrap()]).expect("parse");
    assert_eq!(o.server, "127.0.0.1:19999");
    assert_eq!(o.playback.as_deref(), Some("irvc_vout"));
    assert_eq!(o.dev_rate, 44100);
    // untouched keys keep the TOML defaults
    assert_eq!(o.sample_rate, 40000);
    assert_eq!(o.block_ms, 50);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn cli_rejects_old_flags_and_bad_config() {
    for args in [
        vec!["--server", "127.0.0.1:17600"],
        vec!["--capture", "x"],
        vec!["--block-ms", "40"],
        vec!["--nope"],
        vec!["--config"],
    ] {
        let err = parse(&args).unwrap_err();
        assert!(
            matches!(err, irvc_core::Error::Params(_)),
            "args {args:?}: {err:?}"
        );
    }
    let path = tmp_config("cli_bad.toml", "not_a_key = 1\n");
    let err = parse(&["--config", path.to_str().unwrap()]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Params(_)), "{err:?}");
    let _ = std::fs::remove_file(&path);
    let path = tmp_config("cli_zero_rate.toml", "client_dev_rate = 0\n");
    let err = parse(&["--config", path.to_str().unwrap()]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Params(_)), "{err:?}");
    let _ = std::fs::remove_file(&path);
    let path = tmp_config("cli_zero_gain.toml", "client_input_gain = 0\n");
    let err = parse(&["--config", path.to_str().unwrap()]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Params(_)), "{err:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn cli_missing_config_file_is_io_error() {
    let err = parse(&["--config", "/nonexistent/irvc-client.toml"]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Io(_)), "{err:?}");
}
