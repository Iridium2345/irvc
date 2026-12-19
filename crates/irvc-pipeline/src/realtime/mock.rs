//! Mock audio peer for the realtime TCP stream (tests and stress runs).

use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use irvc_core::{Error, Result};

use super::frame;

/// Mock client parameters.
#[derive(Debug, Clone)]
pub struct MockOpts {
    pub addr: String,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub block_ms: u32,
    pub stream_id: u32,
}

/// Summary of a mock client run.
#[derive(Debug, Clone, Copy, Default)]
pub struct MockStats {
    pub frames_sent: u64,
    pub frames_recv: u64,
    pub samples_recv: u64,
    pub max_send_lag_ms: f64,
}

/// Speech-like synthetic block: two sines with a slow frequency sweep and a
/// syllable-rate (4 Hz) amplitude envelope so the noise-floor VAD sees
/// speech-like modulation rather than a steady tone.
fn synth(start: u64, len: usize, sr: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let sr = sr as f64;
    for i in 0..len {
        let n = (start + i as u64) as f64;
        let t = n / sr;
        let f = 180.0 + 40.0 * (t * 0.7).sin();
        let phase = 2.0 * std::f64::consts::PI * f * t;
        let env = 0.55 + 0.45 * (2.0 * std::f64::consts::PI * 4.0 * t).sin();
        let v = env * (0.22 * phase.sin() + 0.06 * (2.0 * phase).sin());
        out.push(v as f32);
    }
    out
}

fn reader_loop(mut reader: TcpStream, frames: Arc<AtomicU64>, samples: Arc<AtomicU64>) {
    loop {
        match frame::read_frame(&mut reader) {
            Ok(Some(f)) => {
                frames.fetch_add(1, Ordering::Relaxed);
                samples.fetch_add(f.samples.len() as u64, Ordering::Relaxed);
            }
            Ok(None) | Err(_) => return,
        }
    }
}

/// Connect to `opts.addr`, push synthetic blocks at real-time pace for
/// `opts.duration_ms`, then send a zero-length frame and drain replies.
pub fn run_client(opts: &MockOpts) -> Result<MockStats> {
    let stream = TcpStream::connect(&opts.addr).map_err(|e| Error::io(format!("connect: {e}")))?;
    let mut writer = stream
        .try_clone()
        .map_err(|e| Error::io(format!("clone stream: {e}")))?;
    let frames = Arc::new(AtomicU64::new(0));
    let samples = Arc::new(AtomicU64::new(0));
    let (f2, s2) = (Arc::clone(&frames), Arc::clone(&samples));
    let reader_thread = thread::spawn(move || reader_loop(stream, f2, s2));
    let block = ((opts.sample_rate as u64 * opts.block_ms as u64) / 1000).max(1) as usize;
    let n_blocks = opts.duration_ms.div_ceil(opts.block_ms.max(1) as u64);
    let max_lag_ms = push_paced(&mut writer, opts, block, n_blocks)?;
    let _ = writer.shutdown(std::net::Shutdown::Write);
    let _ = reader_thread.join();
    Ok(MockStats {
        frames_sent: n_blocks,
        frames_recv: frames.load(Ordering::Relaxed),
        samples_recv: samples.load(Ordering::Relaxed),
        max_send_lag_ms: max_lag_ms,
    })
}

/// Push `n_blocks` synthetic frames at real-time pace; returns the max send
/// lag behind schedule in ms.
fn push_paced(writer: &mut TcpStream, opts: &MockOpts, block: usize, n_blocks: u64) -> Result<f64> {
    let start = Instant::now();
    let mut pos: u64 = 0;
    let mut max_lag_ms = 0.0f64;
    for k in 0..n_blocks {
        let target = start + Duration::from_millis(k * opts.block_ms as u64);
        let now = Instant::now();
        if target > now {
            thread::sleep(target - now);
        }
        let lag = Instant::now()
            .saturating_duration_since(target)
            .as_secs_f64()
            * 1000.0;
        max_lag_ms = max_lag_ms.max(lag);
        let block_samples = synth(pos, block, opts.sample_rate);
        pos += block as u64;
        frame::write_frame(
            writer,
            opts.stream_id,
            k as u32,
            opts.sample_rate,
            &block_samples,
        )?;
    }
    frame::write_frame(
        writer,
        opts.stream_id,
        n_blocks as u32,
        opts.sample_rate,
        &[],
    )?;
    Ok(max_lag_ms)
}
