//! One realtime window through the front, index, protect, generator and the
//! window-local post steps. Overlap-save in the engine supplies the context;
//! the front rows are kept in the session so each hop only computes the
//! trailing span (`rt_front_ctx_ms` context + hop) and appends its last hop
//! rows to the cached window rows.

use irvc_core::{Error, Result};

use super::stages::{GeneratorInputs, align_lengths};
use super::{OfflinePipeline, StageBackends};
use crate::post;
use crate::realtime::state::{FrontRows, Session};

/// ContentVec features and RMVPE `(pitch, pitchf)` of one window.
type WindowFront = (Result<Vec<f32>>, Result<(Vec<i64>, Vec<f32>)>);

/// Run front features and f0 for one window: concurrently when
/// [`StageBackends::front_parallel`] allows it, otherwise sequentially.
fn front_stages(
    pipe: &OfflinePipeline,
    backends: &StageBackends<'_>,
    window: &[f32],
    sr: u32,
) -> WindowFront {
    if !backends.front_parallel() {
        let feats = pipe.run_features(window, backends.features, sr, 0);
        let f0 = pipe.run_f0(window, backends.f0, sr, 0);
        return (feats, f0);
    }
    std::thread::scope(|s| {
        let f = s.spawn(|| pipe.run_features(window, backends.features, sr, 0));
        let f0 = pipe.run_f0(window, backends.f0, sr, 0);
        let feats = match f.join() {
            Ok(r) => r,
            Err(_) => Err(Error::inference("window features thread panicked")),
        };
        (feats, f0)
    })
}

/// Fit `audio` to `len` samples: trim the excess, pad short output with zeros.
fn fit_len(mut audio: Vec<f32>, len: usize) -> Vec<f32> {
    if audio.len() > len {
        audio.truncate(len);
    } else if audio.len() < len {
        audio.resize(len, 0.0);
    }
    audio
}

/// Run the front on `span` and align `pitch`/`pitchf` to the feature rows.
fn front_rows(
    pipe: &OfflinePipeline,
    backends: &StageBackends<'_>,
    span: &[f32],
    sr: u32,
) -> Result<(Vec<f32>, Vec<i64>, Vec<f32>)> {
    let (feats_res, f0_res) = front_stages(pipe, backends, span, sr);
    let feats = feats_res?;
    let (mut pitch, mut pitchf) = f0_res?;
    let dim = pipe.meta.feature_dim;
    if dim == 0 || feats.len() % dim != 0 {
        return Err(Error::shape(format!(
            "window features len {} not divisible by {dim}",
            feats.len()
        )));
    }
    let rows = feats.len() / dim;
    if rows == 0 {
        return Err(Error::shape("window produced zero frames"));
    }
    align_lengths(rows, dim, &mut pitch, &mut pitchf)?;
    Ok((feats, pitch, pitchf))
}

/// Shift the cached rows left by `hop_rows` and append the new tail rows.
fn roll_rows(front: &mut FrontRows, dim: usize, hop_rows: usize, tail: (&[f32], &[i64], &[f32])) {
    front.feats.drain(..hop_rows * dim);
    front.feats.extend_from_slice(tail.0);
    front.pitch.drain(..hop_rows);
    front.pitch.extend_from_slice(tail.1);
    front.pitchf.drain(..hop_rows);
    front.pitchf.extend_from_slice(tail.2);
}

/// Whether the session's cached front rows can serve an incremental update.
fn cache_usable(front: &FrontRows, dim: usize, hop_rows: usize) -> bool {
    front.rows > hop_rows
        && front.feats.len() == front.rows * dim
        && front.pitch.len() == front.rows
        && front.pitchf.len() == front.rows
}

/// Geometry of the incremental front path.
struct FrontGeo {
    dim: usize,
    hop_rows: usize,
    hop: usize,
    ctx: usize,
}

/// Incremental front: compute only the trailing `ctx + hop` span, roll its
/// last `hop_rows` rows into the cached window rows and return them.
fn incremental_front(
    pipe: &OfflinePipeline,
    backends: &StageBackends<'_>,
    window: &[f32],
    session: &mut Session,
    geo: &FrontGeo,
) -> Result<(Vec<f32>, Vec<i64>, Vec<f32>)> {
    let sr = pipe.meta.sample_rate;
    let span = &window[window.len() - (geo.ctx + geo.hop)..];
    let (feats_s, pitch_s, pitchf_s) = front_rows(pipe, backends, span, sr)?;
    let span_rows = feats_s.len() / geo.dim;
    if span_rows < geo.hop_rows {
        return Err(Error::shape(format!(
            "front span rows {span_rows} < hop rows {}",
            geo.hop_rows
        )));
    }
    let start = span_rows - geo.hop_rows;
    roll_rows(
        &mut session.front,
        geo.dim,
        geo.hop_rows,
        (
            &feats_s[start * geo.dim..],
            &pitch_s[start..],
            &pitchf_s[start..],
        ),
    );
    let f = &session.front;
    Ok((f.feats.clone(), f.pitch.clone(), f.pitchf.clone()))
}

impl OfflinePipeline {
    /// Front rows for one window: incremental when `rt_front_ctx_ms > 0` and
    /// the cached rows align with this window, otherwise the whole window is
    /// computed and cached for the next hop.
    fn window_front(
        &self,
        window: &[f32],
        backends: &StageBackends<'_>,
        session: &mut Session,
    ) -> Result<(Vec<f32>, Vec<i64>, Vec<f32>)> {
        let sr = self.meta.sample_rate;
        let dim = self.meta.feature_dim;
        let frame = (sr / 100).max(1) as usize;
        let ctx = self.params.rt_front_ctx_ms as usize * sr as usize / 1000;
        let hop = self.params.rt_hop_ms as usize * sr as usize / 1000;
        let hop_rows = hop / frame;
        let usable = ctx > 0
            && window.len().is_multiple_of(frame)
            && ctx.is_multiple_of(frame)
            && hop.is_multiple_of(frame)
            && hop < window.len()
            && cache_usable(&session.front, dim, hop_rows);
        session.front_builds += 1;
        if !usable {
            let (feats, pitch, pitchf) = front_rows(self, backends, window, sr)?;
            session.front = FrontRows {
                rows: feats.len() / dim,
                feats: feats.clone(),
                pitch: pitch.clone(),
                pitchf: pitchf.clone(),
            };
            return Ok((feats, pitch, pitchf));
        }
        let geo = FrontGeo {
            dim,
            hop_rows,
            hop,
            ctx,
        };
        incremental_front(self, backends, window, session, &geo)
    }

    /// Process one realtime window (samples at the model sample rate) and
    /// return window-length output. Uses the session RNG (continuous across
    /// hops) and applies the window-local post chain (RMS mix, optional
    /// denoise `clean_audio`, smoothed peak-normalisation gain).
    pub fn window_hop(
        &self,
        window: &[f32],
        backends: &StageBackends<'_>,
        session: &mut Session,
    ) -> Result<Vec<f32>> {
        let sr = self.meta.sample_rate;
        let dim = self.meta.feature_dim;
        let (mut feats, pitch, pitchf) = self.window_front(window, backends, session)?;
        let t_len = feats.len() / dim;
        if t_len == 0 {
            return Err(Error::shape("window produced zero frames"));
        }
        self.apply_index(&mut feats, t_len)?;
        self.protect_rows(&mut feats, t_len, &pitchf)?;
        let rnd = session.draw_rnd(t_len)?;
        let inputs = GeneratorInputs {
            feats: &feats,
            pitch: &pitch,
            pitchf: &pitchf,
            rnd: &rnd,
            t_len,
        };
        let mut audio = fit_len(
            self.run_generator(backends.generator, &inputs)?,
            window.len(),
        );
        post::change_rms(window, &mut audio, sr, self.params.rms_mix_rate);
        if self.params.clean_audio {
            audio = crate::denoise::spectral_gate(&audio, sr, self.params.clean_strength);
        }
        let peak = audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let gain = session.gain.target(peak);
        if gain != 1.0 {
            for v in audio.iter_mut() {
                *v *= gain;
            }
        }
        Ok(audio)
    }
}
