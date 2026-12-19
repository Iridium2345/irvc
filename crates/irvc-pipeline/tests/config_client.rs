//! Client keys of the shared TOML config (`client_*`).

use irvc_core::Error;
use irvc_pipeline::config::Params;

#[test]
fn client_keys_have_defaults_and_parse() {
    let p = Params::default();
    assert_eq!(p.client_server, "127.0.0.1:17600");
    assert_eq!(p.client_capture, "@DEFAULT_SOURCE@");
    assert_eq!(p.client_playback, "@DEFAULT_SINK@");
    assert_eq!(p.client_dev_rate, 48000);
    assert_eq!(p.client_dev_block_ms, 20);
    assert_eq!(p.client_input_wav, "");
    assert_eq!(p.client_output_wav, "");
    assert_eq!(p.client_duration_ms, 0);
    assert_eq!(p.client_stream_id, 1);
    assert!((p.client_input_gain - 1.0).abs() < 1e-6);
    p.validate_config().expect("client defaults are valid");
    let text = "client_server = \"10.0.0.2:17600\"\n\
client_capture = \"alsa_input.usb\"\n\
client_playback = \"irvc_vout\"\n\
client_dev_rate = 44100\n\
client_dev_block_ms = 10\n\
client_input_wav = \"/tmp/in.wav\"\n\
client_output_wav = \"/tmp/out.wav\"\n\
client_duration_ms = 5000\n\
client_stream_id = 7\n\
client_input_gain = 4.5\n";
    let q = Params::from_toml(text).expect("client keys parse");
    assert_eq!(q.client_server, "10.0.0.2:17600");
    assert_eq!(q.client_capture, "alsa_input.usb");
    assert_eq!(q.client_playback, "irvc_vout");
    assert_eq!(q.client_dev_rate, 44100);
    assert_eq!(q.client_dev_block_ms, 10);
    assert_eq!(q.client_input_wav, "/tmp/in.wav");
    assert_eq!(q.client_output_wav, "/tmp/out.wav");
    assert_eq!(q.client_duration_ms, 5000);
    assert_eq!(q.client_stream_id, 7);
    assert!((q.client_input_gain - 4.5).abs() < 1e-6);
    q.validate_config().expect("parsed client config is valid");
}

#[test]
fn client_keys_reject_bad_values() {
    for text in [
        "client_dev_rate = 0\n",
        "client_dev_block_ms = 0\n",
        "client_dev_rate = -1\n",
        "client_server = 5\n",
        "client_dev_rate = \"fast\"\n",
        "client_stream_id = -2\n",
    ] {
        let res = Params::from_toml(text).and_then(|p| p.validate_config());
        assert!(
            matches!(res, Err(Error::Params(_))),
            "case `{text}`: {res:?}"
        );
    }
}
