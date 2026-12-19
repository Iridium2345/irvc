//! TCP link to `irvc-v2 serve`: framed sends paced on the wall clock and a
//! blocking receive loop over the same connection.

use std::io::Write;
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

use irvc_core::{Error, Result};
use irvc_pipeline::realtime::frame;

/// Client side of the framed TCP stream.
pub struct Link {
    stream: TcpStream,
    stream_id: u32,
    sample_rate: u32,
    block_ms: u32,
    seq: u32,
    start: Instant,
    last_lag_ms: f64,
}

impl Link {
    /// Connect to `addr` and enable `TCP_NODELAY`.
    pub fn connect(addr: &str, stream_id: u32, sample_rate: u32, block_ms: u32) -> Result<Self> {
        let stream =
            TcpStream::connect(addr).map_err(|e| Error::io(format!("connect {addr}: {e}")))?;
        stream
            .set_nodelay(true)
            .map_err(|e| Error::io(format!("set_nodelay: {e}")))?;
        Ok(Self {
            stream,
            stream_id,
            sample_rate,
            block_ms,
            seq: 0,
            start: Instant::now(),
            last_lag_ms: 0.0,
        })
    }

    /// Send the next input block, sleeping until its scheduled wall-clock
    /// slot (`start + seq * block_ms`) so the server never builds backlog.
    ///
    /// The schedule is anchored at the first block: capture device startup
    /// (stream open, first block) can take seconds and must not count as lag.
    pub fn send_block(&mut self, block: &[f32]) -> Result<()> {
        if self.seq == 0 {
            self.start = Instant::now();
        }
        let target =
            self.start + Duration::from_millis(self.seq as u64 * self.block_ms.max(1) as u64);
        let now = Instant::now();
        if target > now {
            std::thread::sleep(target - now);
        }
        self.last_lag_ms = Instant::now()
            .saturating_duration_since(target)
            .as_secs_f64()
            * 1000.0;
        frame::write_frame(
            &mut self.stream,
            self.stream_id,
            self.seq,
            self.sample_rate,
            block,
        )?;
        self.stream
            .flush()
            .map_err(|e| Error::io(format!("flush: {e}")))?;
        self.seq += 1;
        Ok(())
    }

    /// Send the zero-length terminator frame and half-close the write side.
    ///
    /// The short pause lets a peer that already closed surface its reset on
    /// the terminator write instead of silently accepting it.
    pub fn finish(&mut self) -> Result<()> {
        std::thread::sleep(Duration::from_millis(5));
        frame::write_frame(
            &mut self.stream,
            self.stream_id,
            self.seq,
            self.sample_rate,
            &[],
        )?;
        self.stream
            .flush()
            .map_err(|e| Error::io(format!("flush: {e}")))?;
        self.stream
            .shutdown(Shutdown::Write)
            .map_err(|e| Error::io(format!("shutdown: {e}")))?;
        Ok(())
    }

    /// Second handle on the same connection, for the receive thread.
    pub fn try_clone(&self) -> Result<TcpStream> {
        self.stream
            .try_clone()
            .map_err(|e| Error::io(format!("clone stream: {e}")))
    }

    /// Frames sent so far.
    pub fn sent(&self) -> u32 {
        self.seq
    }

    /// Send lag of the last block behind its scheduled slot, in ms.
    pub fn last_lag_ms(&self) -> f64 {
        self.last_lag_ms
    }
}

/// Read output frames from `stream` until EOF, handing each to `on_frame`.
/// Returns `Ok(())` on a clean EOF; framing errors are returned.
pub fn recv_loop<F: FnMut(frame::Frame) -> Result<()>>(
    stream: &mut TcpStream,
    mut on_frame: F,
) -> Result<()> {
    while let Some(f) = frame::read_frame(stream)? {
        on_frame(f)?;
    }
    Ok(())
}
