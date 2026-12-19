//! Client main loop: capture -> client resample -> paced TCP sends ->
//! receive thread -> playback (PulseAudio sink or output WAV).

use std::net::TcpStream;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use irvc_core::{Error, Result};
use irvc_pipeline::resample;
use irvc_pipeline::wav;

use crate::audio::{PulseIn, PulseOut};
use crate::cli::ClientOpts;
use crate::link::{Link, recv_loop};
use crate::queue::Queue;
use crate::resample_blocks::{BlockPlan, to_device, to_model};

/// Summary printed by `irvc-v2-client`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClientStats {
    pub frames_sent: u64,
    pub frames_recv: u64,
    pub out_samples: u64,
    pub max_send_lag_ms: f64,
}

/// Capture source: PulseAudio input or a WAV file (`client_input_wav`).
enum Source {
    Wav { samples: Vec<f32>, pos: usize },
    Pulse(PulseIn),
}

impl Source {
    fn open(opts: &ClientOpts) -> Result<Self> {
        if let Some(path) = &opts.input_wav {
            let (sr, x) = wav::read_wav(path)?;
            let x = if sr == opts.dev_rate {
                x
            } else {
                resample::resample(&x, sr, opts.dev_rate)?
            };
            return Ok(Self::Wav { samples: x, pos: 0 });
        }
        let dev = opts
            .capture
            .clone()
            .unwrap_or_else(|| "@DEFAULT_SOURCE@".to_string());
        Ok(Self::Pulse(PulseIn::open(&dev, opts.dev_rate)?))
    }

    fn read(&mut self, n: usize) -> Result<Vec<f32>> {
        match self {
            Self::Pulse(p) => p.read_f32(n),
            Self::Wav { samples, pos } => {
                let avail = samples.len().saturating_sub(*pos).min(n);
                let mut out = vec![0.0f32; n];
                out[..avail].copy_from_slice(&samples[*pos..*pos + avail]);
                *pos += avail;
                Ok(out)
            }
        }
    }

    fn exhausted(&self) -> bool {
        matches!(self, Self::Wav { samples, pos } if *pos >= samples.len())
    }
}

/// Output of the playback thread.
struct Played {
    wav: Vec<f32>,
    samples: u64,
}

/// Receive/playback worker threads of one session.
struct Workers {
    q: Arc<Queue>,
    recv: JoinHandle<Result<(u64, u64)>>,
    play: JoinHandle<Result<Played>>,
}

impl Workers {
    fn spawn(stream: TcpStream, plan: BlockPlan, opts: &ClientOpts) -> Self {
        let q = Arc::new(Queue::new());
        let qr = Arc::clone(&q);
        let recv = thread::spawn(move || recv_thread(stream, plan, qr));
        let qp = Arc::clone(&q);
        let play_opts = opts.clone();
        let dev_block = plan.dev_block();
        let play = thread::spawn(move || playback_loop(&qp, &play_opts, dev_block));
        Self { q, recv, play }
    }

    /// Wait for the receive and playback threads; on a send error close the
    /// queue first so both threads unwind and the error is the one returned.
    fn finish(self, sent: Result<f64>) -> Result<(u64, Played, f64)> {
        let lag = match sent {
            Ok(lag) => lag,
            Err(e) => {
                self.q.close();
                let _ = self.recv.join();
                let _ = self.play.join();
                return Err(e);
            }
        };
        let recv_res = self
            .recv
            .join()
            .map_err(|_| Error::inference("receiver thread panicked"))?;
        self.q.close();
        let play_res = self
            .play
            .join()
            .map_err(|_| Error::inference("playback thread panicked"))?;
        let (frames_recv, _recv_samples) = recv_res?;
        Ok((frames_recv, play_res?, lag))
    }
}

/// Receive thread body: resample each server frame to the device rate and
/// push it to the playback queue.
fn recv_thread(mut stream: TcpStream, plan: BlockPlan, q: Arc<Queue>) -> Result<(u64, u64)> {
    let mut frames = 0u64;
    let mut samples = 0u64;
    recv_loop(&mut stream, |f| {
        let y = to_device(&f.samples, plan.model_rate(), plan.dev_rate())?;
        frames += 1;
        samples += y.len() as u64;
        q.push(&y);
        Ok(())
    })?;
    Ok((frames, samples))
}

/// Playback thread body: write blocks to the Pulse sink or collect for WAV.
fn playback_loop(q: &Queue, opts: &ClientOpts, dev_block: usize) -> Result<Played> {
    if opts.output_wav.is_some() {
        let mut all = Vec::new();
        while let Some(chunk) = q.pop(dev_block) {
            all.extend_from_slice(&chunk);
        }
        let samples = all.len() as u64;
        return Ok(Played { wav: all, samples });
    }
    let dev = opts
        .playback
        .clone()
        .unwrap_or_else(|| "@DEFAULT_SINK@".to_string());
    let mut out = PulseOut::open(&dev, opts.dev_rate)?;
    let mut samples = 0u64;
    while let Some(mut chunk) = q.pop(dev_block) {
        if chunk.len() < dev_block {
            chunk.resize(dev_block, 0.0);
        }
        out.write_f32(&chunk)?;
        samples += chunk.len() as u64;
    }
    out.drain()?;
    Ok(Played {
        wav: Vec::new(),
        samples,
    })
}

/// Capture loop: read device blocks, accumulate one model block, resample
/// and send it (the link paces sends on the wall clock). Returns the max send
/// lag and the peak absolute input level seen (before `client_input_gain`).
fn send_loop(
    source: &mut Source,
    link: &mut Link,
    opts: &ClientOpts,
    plan: BlockPlan,
) -> Result<(f64, f32)> {
    let start = Instant::now();
    let deadline = opts.duration_ms.map(|ms| start + Duration::from_millis(ms));
    let mut buf: Vec<f32> = Vec::with_capacity(plan.dev_per_model_block() * 2);
    let mut max_lag = 0.0f64;
    let mut peak = 0.0f32;
    loop {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        if source.exhausted() {
            break;
        }
        let blk = source.read(plan.dev_block())?;
        for &v in &blk {
            peak = peak.max(v.abs());
        }
        buf.extend_from_slice(&blk);
        if buf.len() >= plan.dev_per_model_block() {
            let gain = opts.input_gain;
            let take: Vec<f32> = buf
                .drain(..plan.dev_per_model_block())
                .map(|v| if gain == 1.0 { v } else { v * gain })
                .collect();
            let model = to_model(&take, plan.dev_rate(), plan.model_rate())?;
            link.send_block(&model)?;
            max_lag = max_lag.max(link.last_lag_ms());
        }
    }
    link.finish()?;
    Ok((max_lag, peak))
}

/// Run one client session from capture to playback; the connection stays
/// open until the capture source ends (`--duration-ms`, WAV EOF, error).
pub fn run(opts: &ClientOpts) -> Result<ClientStats> {
    let plan = BlockPlan::with_dev_block(
        opts.dev_rate,
        opts.sample_rate,
        opts.block_ms,
        opts.dev_block_ms,
    )?;
    let mut source = Source::open(opts)?;
    let mut link = Link::connect(
        &opts.server,
        opts.stream_id,
        opts.sample_rate,
        opts.block_ms,
    )?;
    let workers = Workers::spawn(link.try_clone()?, plan, opts);
    let sent = send_loop(&mut source, &mut link, opts, plan);
    drop(source);
    let peak = sent.as_ref().map(|&(_, p)| p).unwrap_or(0.0);
    let (frames_recv, played, max_lag) = workers.finish(sent.map(|(lag, _)| lag))?;
    if peak > 0.0 && peak * opts.input_gain < 0.01 {
        eprintln!(
            "warning: input peak {:.4} is very low (after gain {:.4}); raise client_input_gain or the microphone level",
            peak,
            peak * opts.input_gain
        );
    }
    if let Some(path) = &opts.output_wav {
        wav::write_wav_f32(path, opts.dev_rate, &played.wav)?;
    }
    Ok(ClientStats {
        frames_sent: link.sent() as u64,
        frames_recv,
        out_samples: played.samples,
        max_send_lag_ms: max_lag,
    })
}
