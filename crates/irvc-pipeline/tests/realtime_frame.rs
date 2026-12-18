//! Real-time frame protocol contract tests (no models needed).

use std::io::Cursor;

use irvc_pipeline::realtime::frame::{self, Frame, HEADER_LEN};

fn samples(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.37).sin() * 0.8).collect()
}

#[test]
fn encode_decode_roundtrip_with_pcm16_error_bound() {
    let src = samples(64);
    let bytes = frame::encode(7, 3, 40000, &src).expect("encode");
    assert_eq!(bytes.len(), HEADER_LEN + src.len() * 2);
    assert_eq!(&bytes[..4], b"IRVC");
    let f = frame::decode(&bytes).expect("decode");
    assert_eq!(f.stream_id, 7);
    assert_eq!(f.seq, 3);
    assert_eq!(f.sample_rate, 40000);
    assert_eq!(f.samples.len(), src.len());
    for (got, want) in f.samples.iter().zip(&src) {
        assert!(
            (got - want).abs() <= 1.0 / 32767.0 + 1e-6,
            "pcm16 error too large: {got} vs {want}"
        );
    }
}

#[test]
fn write_read_stream_roundtrip_and_eof() {
    let mut buf: Vec<u8> = Vec::new();
    frame::write_frame(&mut buf, 1, 0, 16000, &[0.25, -0.25]).expect("frame 0");
    frame::write_frame(&mut buf, 1, 1, 16000, &[0.5]).expect("frame 1");
    let mut cur = Cursor::new(buf);
    let a: Frame = frame::read_frame(&mut cur)
        .expect("read 0")
        .expect("frame present");
    assert_eq!((a.stream_id, a.seq, a.sample_rate), (1, 0, 16000));
    assert_eq!(a.samples.len(), 2);
    assert!((a.samples[0] - 0.25).abs() < 1e-3);
    let b = frame::read_frame(&mut cur)
        .expect("read 1")
        .expect("frame present");
    assert_eq!((b.seq, b.samples.len()), (1, 1));
    assert!(frame::read_frame(&mut cur).expect("clean eof").is_none());
}

#[test]
fn bad_magic_and_truncated_frames_are_explicit_errors() {
    let bytes = frame::encode(1, 0, 40000, &samples(8)).expect("encode");
    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert!(frame::decode(&bad).is_err(), "bad magic must error");
    assert!(
        frame::decode(&bytes[..bytes.len() - 1]).is_err(),
        "truncated body"
    );
    assert!(
        frame::decode(&bytes[..HEADER_LEN - 1]).is_err(),
        "truncated header"
    );
}

#[test]
fn oversized_and_short_header_are_rejected() {
    let too_many = vec![0.0f32; 65536];
    assert!(
        frame::encode(1, 0, 40000, &too_many).is_err(),
        "nsamples u16 limit"
    );
    let mut cur = Cursor::new(vec![0u8; 8]);
    assert!(
        frame::read_frame(&mut cur).is_err(),
        "short header is an error"
    );
}
