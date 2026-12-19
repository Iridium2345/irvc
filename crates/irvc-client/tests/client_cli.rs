//! CLI option contract of `irvc-v2-client`.

use irvc_client::cli::{ClientOpts, parse_args};

fn parse(xs: &[&str]) -> irvc_core::Result<ClientOpts> {
    let v: Vec<String> = xs.iter().map(|s| s.to_string()).collect();
    parse_args(&v)
}

#[test]
fn defaults_match_spec() {
    let o = parse(&[]).expect("defaults");
    assert_eq!(o.server, "127.0.0.1:17600");
    assert_eq!(o.sample_rate, 40000);
    assert_eq!(o.block_ms, 50);
    assert_eq!(o.dev_rate, 48000);
    assert_eq!(o.dev_block_ms, 20);
    assert_eq!(o.stream_id, 1);
    assert!(o.capture.is_none());
    assert!(o.playback.is_none());
    assert!(o.input_wav.is_none());
    assert!(o.output_wav.is_none());
    assert!(o.duration_ms.is_none());
}

#[test]
fn overrides_parse() {
    let o = parse(&[
        "--server",
        "10.0.0.2:17600",
        "--capture",
        "alsa_input.usb",
        "--playback",
        "irvc_vout",
        "--sample-rate",
        "40000",
        "--block-ms",
        "40",
        "--dev-rate",
        "44100",
        "--dev-block-ms",
        "10",
        "--input-wav",
        "/tmp/in.wav",
        "--output-wav",
        "/tmp/out.wav",
        "--duration-ms",
        "5000",
        "--stream-id",
        "7",
    ])
    .expect("parse");
    assert_eq!(o.server, "10.0.0.2:17600");
    assert_eq!(o.capture.as_deref(), Some("alsa_input.usb"));
    assert_eq!(o.playback.as_deref(), Some("irvc_vout"));
    assert_eq!(o.block_ms, 40);
    assert_eq!(o.dev_rate, 44100);
    assert_eq!(o.dev_block_ms, 10);
    assert_eq!(o.input_wav.unwrap().to_str(), Some("/tmp/in.wav"));
    assert_eq!(o.output_wav.unwrap().to_str(), Some("/tmp/out.wav"));
    assert_eq!(o.duration_ms, Some(5000));
    assert_eq!(o.stream_id, 7);
}

#[test]
fn unknown_option_and_bad_values_are_params_errors() {
    let err = parse(&["--nope"]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Params(_)), "{err:?}");
    let err = parse(&["--dev-rate", "abc"]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Params(_)), "{err:?}");
    let err = parse(&["--block-ms"]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Params(_)), "{err:?}");
}

#[test]
fn invalid_geometry_is_rejected() {
    let err = parse(&["--block-ms", "0"]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Params(_)), "{err:?}");
    let err = parse(&["--dev-rate", "0"]).unwrap_err();
    assert!(matches!(err, irvc_core::Error::Params(_)), "{err:?}");
}
