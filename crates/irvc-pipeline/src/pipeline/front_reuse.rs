//! Optional incremental front reuse (`rt_front_ctx_ms > 0`): each hop
//! recomputes only the trailing `ctx + hop` span of the window and rolls its
//! last hop rows into the cached window rows kept in [`Session`].

use irvc_core::{Error, Result};

use super::window::front_rows;
use super::{OfflinePipeline, StageBackends};
use crate::realtime::state::{FrontRows, Session};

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
    pub(super) fn window_front(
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
}
