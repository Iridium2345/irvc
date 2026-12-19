//! One realtime window through the front, index, protect, generator and the
//! window-local post steps. Overlap-save in the engine supplies the context;
//! with `rt_front_pad_ms` the front runs on the window extended by that much
//! history and lookahead, and only the window rows feed the generator.

use irvc_core::{Error, Result};

use super::align::align_pitchf;
use super::stages::GeneratorInputs;
use super::{OfflinePipeline, StageBackends};
use crate::post;
use crate::realtime::state::Session;

/// ContentVec features and the raw F0 curve of one analysis span.
type WindowFront = (Result<Vec<f32>>, Result<Vec<f32>>);

/// Front rows of an analysis span: raw features and raw F0 rows.
type SpanRows = (Vec<f32>, Vec<f32>);

/// Run front features and raw F0 for one window: concurrently when
/// [`StageBackends::front_parallel`] allows it, otherwise sequentially.
fn front_stages(
    pipe: &OfflinePipeline,
    backends: &StageBackends<'_>,
    window: &[f32],
    sr: u32,
) -> WindowFront {
    if !backends.front_parallel() {
        let feats = pipe.run_features(window, backends.features, sr, 0);
        let f0 = pipe.f0_curve(window, backends.f0, sr, 0);
        return (feats, f0);
    }
    std::thread::scope(|s| {
        let f = s.spawn(|| pipe.run_features(window, backends.features, sr, 0));
        let f0 = pipe.f0_curve(window, backends.f0, sr, 0);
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

/// Run the front on `span`; returns features and raw F0 rows (no autotune,
/// pitch shift or quantization.
pub(super) fn front_rows(
    pipe: &OfflinePipeline,
    backends: &StageBackends<'_>,
    span: &[f32],
    sr: u32,
) -> Result<SpanRows> {
    let (feats_res, f0_res) = front_stages(pipe, backends, span, sr);
    let feats = feats_res?;
    let mut pitchf = f0_res?;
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
    align_pitchf(rows, &mut pitchf)?;
    Ok((feats, pitchf))
}

/// Front on the padded span: run ContentVec/RMVPE on `span`, then slice the
/// rows of the generator window (`pad` samples in from either side).
fn padded_front(
    pipe: &OfflinePipeline,
    backends: &StageBackends<'_>,
    span: &[f32],
    sr: u32,
) -> Result<SpanRows> {
    let dim = pipe.meta.feature_dim;
    let pad_rows = pipe.params.rt_front_pad_ms as usize / 10;
    let w_rows = pipe.params.rt_window_ms as usize / 10;
    let (feats_all, pitchf_all) = front_rows(pipe, backends, span, sr)?;
    let rows_all = feats_all.len() / dim;
    if pad_rows >= rows_all {
        return Err(Error::shape(format!(
            "padded front rows {rows_all} <= pad rows {pad_rows}"
        )));
    }
    let take = w_rows.min(rows_all - pad_rows);
    Ok((
        feats_all[pad_rows * dim..(pad_rows + take) * dim].to_vec(),
        pitchf_all[pad_rows..pad_rows + take].to_vec(),
    ))
}

impl OfflinePipeline {
    /// Front rows and the generator window slice for one analysis span.
    ///
    /// `span` holds `rt_front_pad_ms` of history, the window, and
    /// `rt_front_pad_ms` of lookahead (and equals the window when the pad is
    /// zero).
    fn select_front<'a>(
        &self,
        span: &'a [f32],
        backends: &StageBackends<'_>,
        session: &mut Session,
    ) -> Result<(Vec<f32>, Vec<f32>, &'a [f32])> {
        let sr = self.meta.sample_rate;
        let pad = self.params.rt_front_pad_ms as usize * sr as usize / 1000;
        if pad == 0 {
            let (f, pf) = self.window_front(span, backends, session)?;
            return Ok((f, pf, span));
        }
        let w = self.params.rt_window_ms as usize * sr as usize / 1000;
        if span.len() != w + 2 * pad {
            return Err(Error::shape(format!(
                "window span {} != {}",
                span.len(),
                w + 2 * pad
            )));
        }
        let (f, pf) = padded_front(self, backends, span, sr)?;
        Ok((f, pf, &span[pad..pad + w]))
    }

    /// Cross-window formant EMA over the generator window rows (see
    /// [`crate::formant::smooth_rows_stream`]).
    fn smooth_formant(&self, feats: &mut [f32], t_len: usize, dim: usize, session: &mut Session) {
        let geo = crate::formant::StreamGeo {
            t_len,
            dim,
            strength: self.params.formant_smooth,
            hop_rows: self.params.rt_hop_ms as usize / 10,
        };
        crate::formant::smooth_rows_stream(feats, &geo, &mut session.formant);
    }

    /// Process one window: `span` holds `rt_front_pad_ms` of history, the
    /// window, and `rt_front_pad_ms` of lookahead (equal to the window when
    /// the pad is zero). Returns window-length output. Uses the session RNG
    /// (continuous across hops), the session `proposed_pitch` offset and
    /// noise floor, and applies the window-local post chain (RMS mix, optional
    /// denoise `clean_audio`, smoothed peak-normalisation gain).
    pub fn window_hop(
        &self,
        span: &[f32],
        backends: &StageBackends<'_>,
        session: &mut Session,
    ) -> Result<Vec<f32>> {
        super::refine::reject_realtime_refine(&self.params)?;
        let (mut feats, raw_pitchf, window) = self.select_front(span, backends, session)?;
        let dim = self.meta.feature_dim;
        let t_len = feats.len() / dim;
        if t_len == 0 {
            return Err(Error::shape("window produced zero frames"));
        }
        let raw_feats = feats.clone();
        self.apply_index(&mut feats, t_len)?;
        let up_key = if self.params.proposed_pitch && !self.params.f0_autotune {
            let hop_rows = (self.params.rt_hop_ms as usize / 10).clamp(1, t_len);
            let fresh = if session.proposed.is_empty() {
                &raw_pitchf[..]
            } else {
                &raw_pitchf[t_len - hop_rows..]
            };
            session
                .proposed
                .observe(fresh, self.params.proposed_pitch_threshold)
        } else {
            0
        };
        let (pitch, pitchf) = self.finish_f0(raw_pitchf, up_key);
        self.smooth_formant(&mut feats, t_len, dim, session);
        self.protect_rows(&mut feats, &raw_feats, t_len, &pitchf)?;
        let rnd = session.draw_rnd(t_len)?;
        let inputs = GeneratorInputs {
            feats: &feats,
            pitch: &pitch,
            pitchf: &pitchf,
            rnd: &rnd,
            t_len,
        };
        let audio = fit_len(
            self.run_generator(backends.generator, &inputs)?,
            window.len(),
        );
        Ok(window_post(self, session, window, audio))
    }
}

/// Window-local post chain: RMS mix against the input window, optional
/// denoise, then the session's smoothed peak-normalisation gain.
fn window_post(
    pipe: &OfflinePipeline,
    session: &mut Session,
    window: &[f32],
    mut audio: Vec<f32>,
) -> Vec<f32> {
    let sr = pipe.meta.sample_rate;
    post::change_rms(window, &mut audio, sr, pipe.params.rms_mix_rate);
    if pipe.params.clean_audio {
        audio = crate::denoise::spectral_gate_state(
            &audio,
            sr,
            pipe.params.clean_strength,
            &mut session.denoise,
        );
    }
    let peak = audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let gain = session.gain.target(peak);
    if gain != 1.0 {
        for v in audio.iter_mut() {
            *v *= gain;
        }
    }
    audio
}
