//! End-to-end client test without models or audio devices: WAV source ->
//! paced TCP frames -> echo server -> resampled WAV output.

use std::net::TcpListener;
use std::thread::{self, JoinHandle};

use irvc_client::cli::ClientOpts;
use irvc_client::run::run;
use irvc_pipeline::realtime::frame;
use irvc_pipeline::wav;

fn echo_server(listener: TcpListener) -> usize {
    let (mut s, _) = listener.accept().expect("accept");
    let mut frames = 0usize;
    while let Ok(Some(f)) = frame::read_frame(&mut s) {
        if f.samples.is_empty() {
            break;
        }
        frame::write_frame(&mut s, f.stream_id, f.seq, f.sample_rate, &f.samples).expect("echo");
        frames += 1;
    }
    frames
}

fn sine(sr: u32, n: usize, f: f32, gain: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / sr as f32).sin() * gain)
        .collect()
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64).sqrt()
}

#[test]
fn wav_mode_roundtrip_through_echo_server() {
    let dir = std::env::temp_dir().join("irvc_client_e2e_test");
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let in_path = dir.join("in.wav");
    let out_path = dir.join("out.wav");
    let sr_dev = 48000u32;
    let n = sr_dev as usize;
    wav::write_wav_f32(&in_path, sr_dev, &sine(sr_dev, n, 440.0, 0.4)).expect("write in");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    let srv: JoinHandle<usize> = thread::spawn(move || echo_server(listener));
    let opts = ClientOpts {
        server: addr,
        input_wav: Some(in_path.clone()),
        output_wav: Some(out_path.clone()),
        duration_ms: None,
        ..ClientOpts::default()
    };
    let st = run(&opts).expect("client run");
    let echoed = srv.join().expect("server join");
    assert_eq!(echoed, 20, "1 s of 50 ms blocks must reach the server");
    assert_eq!(st.frames_sent, 20);
    assert_eq!(st.frames_recv, 20);
    assert!(st.out_samples > 0, "no output samples");
    let (sr, y) = wav::read_wav(&out_path).expect("read out");
    assert_eq!(sr, sr_dev);
    assert!(
        (y.len() as isize - n as isize).abs() <= 2,
        "length {}",
        y.len()
    );
    assert!(rms(&y) > 0.1, "output is silent: rms {}", rms(&y));
    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
}
