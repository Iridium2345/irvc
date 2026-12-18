//! One realtime window through the front, index, protect, generator and the
//! window-local post steps. Overlap-save in the engine supplies the context.

use irvc_core::{Error, Result};

use super::stages::{GeneratorInputs, align_lengths};
use super::{OfflinePipeline, StageBackends};
use crate::post;
use crate::realtime::state::Session;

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

impl OfflinePipeline {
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
        let (feats_res, f0_res) = front_stages(self, backends, window, sr);
        let mut feats = feats_res?;
        let (mut pitch, mut pitchf) = f0_res?;
        let dim = self.meta.feature_dim;
        if dim == 0 || feats.len() % dim != 0 {
            return Err(Error::shape(format!(
                "window features len {} not divisible by {dim}",
                feats.len()
            )));
        }
        let t_len = feats.len() / dim;
        if t_len == 0 {
            return Err(Error::shape("window produced zero frames"));
        }
        align_lengths(t_len, dim, &mut pitch, &mut pitchf)?;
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
