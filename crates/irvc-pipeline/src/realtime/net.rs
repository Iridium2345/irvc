//! TCP server loop for the realtime engine: reads inbound frames (arrival
//! timestamps from a reader thread), drives the engine, writes output frames.

use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use irvc_core::{Error, Result};

use super::engine::{EngineConfig, StreamEngine};
use super::frame;

/// Options for one served connection.
#[derive(Debug, Clone, Copy)]
pub struct ServeOpts {
    /// Stop after this many ms (None: until the peer closes).
    pub duration_ms: Option<u64>,
}

/// Summary of one served connection.
#[derive(Debug, Clone, Copy, Default)]
pub struct ServeStats {
    pub frames_in: u64,
    pub frames_out: u64,
    pub p95_latency_ms: f64,
    pub max_backlog_ms: f64,
}

struct Inbound {
    frame: frame::Frame,
}

fn read_loop(mut reader: TcpStream, tx: mpsc::Sender<Result<Inbound>>, received: Arc<AtomicU64>) {
    loop {
        match frame::read_frame(&mut reader) {
            Ok(Some(f)) => {
                received.fetch_add(f.samples.len() as u64, Ordering::Relaxed);
                if tx.send(Ok(Inbound { frame: f })).is_err() {
                    return;
                }
            }
            Ok(None) => return,
            Err(e) => {
                let _ = tx.send(Err(e));
                return;
            }
        }
    }
}

/// Accept one client on `listener`, serve framed audio until the peer closes,
/// a zero-length frame arrives or `opts.duration_ms` elapses.
///
/// Backlog is measured as input samples received minus samples handed to the
/// engine; exceeding `cfg.backlog_limit_ms` panics (the stress gate).
pub fn serve<F: FnMut(&[f32]) -> Result<Vec<f32>>>(
    listener: &TcpListener,
    engine: &mut StreamEngine<F>,
    cfg: &EngineConfig,
    opts: &ServeOpts,
    post: &mut dyn FnMut(&mut [f32]),
) -> Result<ServeStats> {
    let (stream, _) = listener
        .accept()
        .map_err(|e| Error::io(format!("accept: {e}")))?;
    let reader = stream
        .try_clone()
        .map_err(|e| Error::io(format!("clone stream: {e}")))?;
    let (tx, rx) = mpsc::channel::<Result<Inbound>>();
    let received = Arc::new(AtomicU64::new(0));
    let r2 = Arc::clone(&received);
    let reader_thread = thread::spawn(move || read_loop(reader, tx, r2));
    let mut writer = stream;
    let deadline = opts
        .duration_ms
        .map(|ms| Instant::now() + Duration::from_millis(ms));
    let mut st = ServeState::new(post);
    loop {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let item = match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(v) => v,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let inb = item?;
        if inb.frame.samples.is_empty() {
            break;
        }
        st.consume(&inb.frame, &received, &mut writer, engine, cfg)?;
    }
    st.flush(&mut writer, cfg)?;
    let _ = writer.shutdown(std::net::Shutdown::Both);
    let _ = reader_thread.join();
    let s = engine.stats();
    Ok(ServeStats {
        frames_in: st.frames_in,
        frames_out: st.frames_out,
        p95_latency_ms: s.p95_latency_ms(),
        max_backlog_ms: s.max_backlog_ms.max(st.max_backlog_ms),
    })
}

struct ServeState<'a> {
    post: &'a mut dyn FnMut(&mut [f32]),
    stream_id: Option<u32>,
    expected_seq: u32,
    out_seq: u32,
    out_buf: Vec<f32>,
    frames_in: u64,
    frames_out: u64,
    processed: u64,
    max_backlog_ms: f64,
}

impl<'a> ServeState<'a> {
    fn new(post: &'a mut dyn FnMut(&mut [f32])) -> Self {
        Self {
            post,
            stream_id: None,
            expected_seq: 0,
            out_seq: 0,
            out_buf: Vec::new(),
            frames_in: 0,
            frames_out: 0,
            processed: 0,
            max_backlog_ms: 0.0,
        }
    }

    fn consume<F: FnMut(&[f32]) -> Result<Vec<f32>>>(
        &mut self,
        f: &frame::Frame,
        received: &AtomicU64,
        writer: &mut TcpStream,
        engine: &mut StreamEngine<F>,
        cfg: &EngineConfig,
    ) -> Result<()> {
        self.check_frame(f, cfg)?;
        self.check_backlog(received, cfg);
        let mut out = engine.push_block(&f.samples, Instant::now())?;
        self.processed += f.samples.len() as u64;
        (self.post)(&mut out);
        self.out_buf.extend_from_slice(&out);
        self.emit_blocks(writer, f.stream_id, cfg)
    }

    fn check_frame(&mut self, f: &frame::Frame, cfg: &EngineConfig) -> Result<()> {
        if f.sample_rate != cfg.sample_rate {
            return Err(Error::params(format!(
                "frame sample_rate {} != engine sample_rate {}",
                f.sample_rate, cfg.sample_rate
            )));
        }
        match self.stream_id {
            None => self.stream_id = Some(f.stream_id),
            Some(id) if id != f.stream_id => {
                return Err(Error::params(format!(
                    "frame stream id {} changed from {id}",
                    f.stream_id
                )));
            }
            _ => {}
        }
        if f.seq != self.expected_seq {
            return Err(Error::params(format!(
                "frame seq {} out of order (expected {})",
                f.seq, self.expected_seq
            )));
        }
        self.expected_seq += 1;
        self.frames_in += 1;
        Ok(())
    }

    fn check_backlog(&mut self, received: &AtomicU64, cfg: &EngineConfig) {
        let recv = received.load(Ordering::Relaxed);
        let pending = recv.saturating_sub(self.processed);
        let pending_ms = pending as f64 * 1000.0 / cfg.sample_rate as f64;
        self.max_backlog_ms = self.max_backlog_ms.max(pending_ms);
        if pending_ms > cfg.backlog_limit_ms as f64 {
            panic!(
                "realtime backlog {pending_ms:.1} ms exceeds limit {:.1} ms",
                cfg.backlog_limit_ms
            );
        }
    }

    fn emit_blocks(&mut self, writer: &mut TcpStream, id: u32, cfg: &EngineConfig) -> Result<()> {
        let block = cfg.block_samples();
        while self.out_buf.len() >= block {
            let chunk: Vec<f32> = self.out_buf.drain(..block).collect();
            frame::write_frame(writer, id, self.out_seq, cfg.sample_rate, &chunk)?;
            self.out_seq += 1;
            self.frames_out += 1;
        }
        Ok(())
    }

    fn flush(&mut self, writer: &mut TcpStream, cfg: &EngineConfig) -> Result<()> {
        if self.out_buf.is_empty() {
            return Ok(());
        }
        let id = self.stream_id.unwrap_or(0);
        let rest = std::mem::take(&mut self.out_buf);
        frame::write_frame(writer, id, self.out_seq, cfg.sample_rate, &rest)?;
        self.out_seq += 1;
        self.frames_out += 1;
        Ok(())
    }
}
