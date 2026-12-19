//! Cross-hop streaming pipeline: hop k+1 front-end overlaps hop k generator.
//!
//! A hop window is processed independently: the front stage (ContentVec and
//! RMVPE — concurrently unless both stages share the Vulkan device, see
//! [`StageBackends::front_parallel`] — then index blend, protect and noise
//! draw) feeds the generator. The front stage for hop k+1 runs on a worker
//! thread while the generator for hop k runs on the calling thread; a bounded
//! queue of depth 2 lets the front run one hop ahead.

use std::sync::mpsc::{self, SyncSender};
use std::thread;
use std::time::Instant;

use irvc_core::{Error, Result};

use super::align::align_lengths;
use super::stages::GeneratorInputs;
use super::{OfflinePipeline, StageBackends};
use crate::resample;

/// Products of one hop's front stage consumed by the generator.
struct FrontOut {
    feats: Vec<f32>,
    pitch: Vec<i64>,
    pitchf: Vec<f32>,
    rnd: Vec<f32>,
    t_len: usize,
}

/// Output of a pipelined hop run.
pub struct HopResult {
    /// Generator audio per hop window, in input order.
    pub audio: Vec<Vec<f32>>,
    /// Wall clock from `run` entry to each hop's audio completion, in ms.
    pub done_ms: Vec<f64>,
}

/// Pipelined hop driver over one loaded [`OfflinePipeline`].
pub struct HopPipeline<'a> {
    pipe: &'a OfflinePipeline,
}

impl<'a> HopPipeline<'a> {
    pub fn new(pipe: &'a OfflinePipeline) -> Self {
        Self { pipe }
    }

    /// Process `windows` in order, overlapping each hop's generator with the
    /// next hop's front stage. Any stage failure aborts the whole run and is
    /// returned; no partial audio is produced.
    pub fn run(
        &self,
        backends: &StageBackends<'_>,
        input_sr: u32,
        windows: &[Vec<f32>],
    ) -> Result<HopResult> {
        super::refine::reject_realtime_refine(&self.pipe.params)?;
        if windows.is_empty() {
            return Ok(HopResult {
                audio: Vec::new(),
                done_ms: Vec::new(),
            });
        }
        let (tx, rx) = mpsc::sync_channel::<Result<FrontOut>>(2);
        let started = Instant::now();
        let outcome = thread::scope(|scope| -> Result<HopResult> {
            let front = scope.spawn(move || front_loop(self, backends, input_sr, windows, tx));
            let mut audio = Vec::with_capacity(windows.len());
            let mut done_ms = Vec::with_capacity(windows.len());
            let mut fail: Option<Error> = None;
            for item in rx {
                match item {
                    Ok(front_out) => match self.generate(backends, &front_out) {
                        Ok(hop_audio) => {
                            audio.push(hop_audio);
                            done_ms.push(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        Err(e) => {
                            fail = Some(e);
                            break;
                        }
                    },
                    Err(e) => {
                        fail = Some(e);
                        break;
                    }
                }
            }
            let joined = front.join();
            if let Some(e) = fail {
                return Err(e);
            }
            match joined {
                Ok(Ok(())) => Ok(HopResult { audio, done_ms }),
                Ok(Err(e)) => Err(e),
                Err(_) => Err(Error::inference("hop front stage thread panicked")),
            }
        })?;
        Ok(outcome)
    }

    fn front_hop(
        &self,
        window: &[f32],
        backends: &StageBackends<'_>,
        input_sr: u32,
    ) -> Result<FrontOut> {
        let pipe = self.pipe;
        let sr = pipe.meta.sample_rate;
        let wav_main = if input_sr == sr {
            window.to_vec()
        } else {
            resample::resample(window, input_sr, sr)?
        };
        let (feats_res, f0_res) = front_stages(pipe, backends, &wav_main, sr);
        let mut feats = feats_res?;
        let (mut pitch, mut pitchf) = f0_res?;
        let dim = pipe.meta.feature_dim;
        if dim == 0 || feats.len() % dim != 0 {
            return Err(Error::shape(format!(
                "hop features len {} not divisible by {dim}",
                feats.len()
            )));
        }
        let t_len = feats.len() / dim;
        if t_len == 0 {
            return Err(Error::shape("hop window produced zero frames"));
        }
        align_lengths(t_len, dim, &mut pitch, &mut pitchf)?;
        let raw_feats = feats.clone();
        pipe.apply_index(&mut feats, t_len)?;
        crate::formant::smooth_rows(&mut feats, t_len, dim, pipe.params.formant_smooth);
        pipe.protect_rows(&mut feats, &raw_feats, t_len, &pitchf)?;
        let rnd = pipe.draw_rnd(t_len)?;
        Ok(FrontOut {
            feats,
            pitch,
            pitchf,
            rnd,
            t_len,
        })
    }

    fn generate(&self, backends: &StageBackends<'_>, f: &FrontOut) -> Result<Vec<f32>> {
        let inputs = GeneratorInputs {
            feats: &f.feats,
            pitch: &f.pitch,
            pitchf: &f.pitchf,
            rnd: &f.rnd,
            t_len: f.t_len,
        };
        self.pipe.run_generator(backends.generator, &inputs)
    }
}

/// ContentVec features and RMVPE `(pitch, pitchf)` results of one hop.
type HopFront = (Result<Vec<f32>>, Result<(Vec<i64>, Vec<f32>)>);

/// Run the ContentVec and RMVPE front stages for one hop window: concurrently
/// when [`StageBackends::front_parallel`] allows it, otherwise sequentially on
/// this thread.
fn front_stages(
    pipe: &OfflinePipeline,
    backends: &StageBackends<'_>,
    wav_main: &[f32],
    sr: u32,
) -> HopFront {
    if !backends.front_parallel() {
        let feats = pipe.run_features(wav_main, backends.features, sr, 0);
        let f0 = pipe.run_f0(wav_main, backends.f0, sr, 0);
        return (feats, f0);
    }
    thread::scope(|s| {
        let f = s.spawn(|| pipe.run_features(wav_main, backends.features, sr, 0));
        let f0 = pipe.run_f0(wav_main, backends.f0, sr, 0);
        let feats = match f.join() {
            Ok(r) => r,
            Err(_) => Err(Error::inference("hop features stage thread panicked")),
        };
        (feats, f0)
    })
}

fn front_loop(
    hop: &HopPipeline<'_>,
    backends: &StageBackends<'_>,
    input_sr: u32,
    windows: &[Vec<f32>],
    tx: SyncSender<Result<FrontOut>>,
) -> Result<()> {
    for w in windows {
        let r = hop.front_hop(w, backends, input_sr);
        let failed = r.is_err();
        // A closed channel means the generator side stopped; its error is the
        // one already returned to the caller.
        if tx.send(r).is_err() || failed {
            return Ok(());
        }
    }
    Ok(())
}
