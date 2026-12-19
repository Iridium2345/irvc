//! TOML config contract: defaults, parsing, validation and explicit errors.

use irvc_core::Error;
use irvc_pipeline::config::Params;
use irvc_pipeline::export::ExportFormat;

#[test]
fn defaults_match_spec() {
    let p = Params::default();
    assert_eq!(p.pitch, 9);
    assert!((p.index_rate - 0.5).abs() < 1e-6);
    assert_eq!(p.f0_method, "rmvpe");
    assert_eq!(p.sample_rate, 40000);
    assert!((p.protect - 0.2).abs() < 1e-6);
    assert!(p.f0_repair);
    assert!((p.formant_smooth - 0.6).abs() < 1e-6);
    assert_eq!(p.refine_passes, 0);
    assert!((p.rms_mix_rate - 0.25).abs() < 1e-6);
    assert_eq!(p.filter_radius, 5);
    assert_eq!(p.rnd_seed, 42);
    assert!(p.highpass, "highpass defaults on");
    assert!(!p.f0_autotune);
    assert!((p.f0_autotune_strength - 1.0).abs() < 1e-6);
    assert!(!p.proposed_pitch);
    assert!((p.proposed_pitch_threshold - 155.0).abs() < 1e-6);
    assert!(!p.clean_audio);
    assert!((p.clean_strength - 0.5).abs() < 1e-6);
    assert!(!p.post_process);
    assert_eq!(p.resample_sr, 0);
    assert_eq!(p.export_format, ExportFormat::Wav);
    assert_eq!(p.sid, 0);
    assert!(p.rt_vad, "VAD gating defaults on");
    assert_eq!(p.model_dir, "");
    assert_eq!(p.model_path, "");
    assert_eq!(p.index_path, "");
    assert!((p.rt_vad_threshold_low - 2.0).abs() < 1e-6);
    assert!((p.rt_vad_threshold_high - 4.0).abs() < 1e-6);
    assert!((p.client_input_gain - 1.0).abs() < 1e-6);
    p.validate_config().expect("defaults are valid");
}

#[test]
fn toml_parses_core_overrides_and_keeps_defaults() {
    let text = "# comment line\n\
pitch = -5\n\
highpass = false\n\
f0_autotune = true\n\
f0_autotune_strength = 0.5\n\
proposed_pitch = true\n\
proposed_pitch_threshold = 200.0\n\
clean_audio = true\n\
clean_strength = 0.25\n\
resample_sr = 44100\n\
export_format = \"FLAC\"\n\
sid = 1\n\
model_dir = \"/tmp/m\"\n\
model_path = \"gen.onnx\"\n\
index_path = \"idx.index\"\n";
    let p = Params::from_toml(text).expect("valid toml");
    assert_eq!(p.pitch, -5);
    assert!(!p.highpass);
    assert!(p.f0_autotune);
    assert!((p.f0_autotune_strength - 0.5).abs() < 1e-6);
    assert!(p.proposed_pitch);
    assert!((p.proposed_pitch_threshold - 200.0).abs() < 1e-6);
    assert!(p.clean_audio);
    assert!((p.clean_strength - 0.25).abs() < 1e-6);
    assert_eq!(p.resample_sr, 44100);
    assert_eq!(p.export_format, ExportFormat::Flac);
    assert_eq!(p.sid, 1);
    assert_eq!(p.model_dir, "/tmp/m");
    assert_eq!(p.model_path, "gen.onnx");
    assert_eq!(p.index_path, "idx.index");
    // untouched keys keep defaults
    assert_eq!(p.filter_radius, 5);
    assert!((p.index_rate - 0.5).abs() < 1e-6);
    assert!((p.protect - 0.2).abs() < 1e-6);
    assert!(p.f0_repair);
    assert!((p.formant_smooth - 0.6).abs() < 1e-6);
    p.validate_config().expect("parsed config is valid");
}

#[test]
fn toml_parses_post_fx_overrides() {
    let text = "post_process = true\n\
post_reverb = true\n\
post_reverb_room_size = 0.7\n\
post_limiter = true\n\
post_limiter_threshold_db = -3.0\n\
post_gain = true\n\
post_gain_db = 2.5\n\
post_compressor = true\n\
post_compressor_ratio = 4.0\n\
post_delay = true\n\
post_delay_seconds = 0.25\n\
post_delay_feedback = 0.2\n\
post_delay_mix = 0.3\n\
post_lowpass = true\n\
post_lowpass_hz = 6000.0\n";
    let p = Params::from_toml(text).expect("valid toml");
    assert!(p.post_process);
    let fx = p.post;
    assert!((fx.reverb.unwrap().room_size - 0.7).abs() < 1e-6);
    assert!((fx.limiter.unwrap().threshold_db + 3.0).abs() < 1e-6);
    assert_eq!(fx.gain_db, Some(2.5));
    assert!((fx.compressor.unwrap().ratio - 4.0).abs() < 1e-6);
    let d = fx.delay.unwrap();
    assert!((d.delay_seconds - 0.25).abs() < 1e-6);
    assert!((d.feedback - 0.2).abs() < 1e-6);
    assert!((d.mix - 0.3).abs() < 1e-6);
    assert!((fx.lowpass.unwrap().cutoff_hz - 6000.0).abs() < 1e-6);
    p.validate_config().expect("fx config is valid");
}

#[test]
fn empty_toml_is_defaults() {
    let p = Params::from_toml("").expect("empty config");
    assert!(p.highpass);
    assert_eq!(p.sample_rate, 40000);
}

#[test]
fn unknown_key_is_params_error() {
    let err = Params::from_toml("not_a_key = 1\n").unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        matches!(&err, Error::Params(m) if m.contains("not_a_key")),
        "expected Params error naming the key, got {msg}"
    );
}

#[test]
fn wrong_type_is_params_error() {
    let err = Params::from_toml("highpass = 3\n").unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
    let err = Params::from_toml("index_rate = \"high\"\n").unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
}

#[test]
fn out_of_range_values_are_params_errors() {
    for text in [
        "index_rate = 1.5\n",
        "protect = -0.1\n",
        "rms_mix_rate = 2.0\n",
        "filter_radius = 4\n",
        "f0_method = \"crepe\"\n",
        "f0_autotune_strength = 1.5\n",
        "proposed_pitch_threshold = 0.0\n",
        "clean_strength = -0.5\n",
        "formant_smooth = 1.5\n",
        "formant_smooth = -0.1\n",
        "refine_passes = 6\n",
        "resample_sr = 8000\n",
        "post_process = true\npost_reverb = true\npost_reverb_room_size = 2.0\n",
        "post_process = true\npost_delay = true\npost_delay_mix = -1.0\n",
        "post_process = true\npost_lowpass = true\npost_lowpass_hz = 0.0\n",
        "post_process = true\npost_lowpass = true\npost_lowpass_hz = -100.0\n",
        "post_process = true\npost_lowpass = true\npost_lowpass_hz = 20000.0\n",
        "post_process = true\npost_lowpass = true\npost_lowpass_hz = nan\n",
    ] {
        let res = Params::from_toml(text).and_then(|p| p.validate_config());
        let err = res.expect_err(text);
        assert!(matches!(err, Error::Params(_)), "case `{text}`: {err:?}");
    }
}

#[test]
fn unknown_export_format_is_params_error() {
    let err = Params::from_toml("export_format = \"OGG\"\n").unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
}

#[test]
fn export_format_is_case_insensitive() {
    for (s, want) in [
        ("wav", ExportFormat::Wav),
        ("MP3", ExportFormat::Mp3),
        ("Flac", ExportFormat::Flac),
    ] {
        let p = Params::from_toml(&format!("export_format = \"{s}\"\n")).expect("parse");
        assert_eq!(p.export_format, want);
    }
}

#[test]
fn unsupported_toml_syntax_is_rejected() {
    let err = Params::from_toml("[post]\nreverb = true\n").unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
    let err = Params::from_toml("pitch = 1\npitch = 2\n").unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
    for text in [
        "index_rate = nan\n",
        "clean_strength = inf\n",
        "post_process = true\npost_limiter = true\npost_limiter_threshold_db = nan\n",
    ] {
        let err = Params::from_toml(text).unwrap_err();
        assert!(matches!(err, Error::Params(_)), "case `{text}`: {err:?}");
    }
}

#[test]
fn effect_switches_require_post_process_and_params_stay_validated() {
    let err = Params::from_toml("post_reverb = true\n").unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
    let err = Params::from_toml("post_reverb_room_size = 2.0\n").unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
    let err = Params::from_toml("post_lowpass = true\n").unwrap_err();
    assert!(matches!(err, Error::Params(_)), "got {err:?}");
}

#[test]
fn integer_overflow_and_negative_values_are_rejected() {
    for text in ["pitch = 4294967296\n", "rnd_seed = -7\n", "sid = -1\n"] {
        let res = Params::from_toml(text).and_then(|p| p.validate_config());
        assert!(
            matches!(res, Err(Error::Params(_))),
            "case `{text}`: {res:?}"
        );
    }
}
