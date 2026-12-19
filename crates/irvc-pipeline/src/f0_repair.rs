//! F0 post-processing: repair obvious octave jumps and spikes in the curve.

/// Radius (frames) of the voiced neighbour window around each frame.
const RADIUS: usize = 2;
/// A voiced frame differing from its voiced neighbourhood median by more than
/// this factor is treated as a wrong jump and replaced by that median.
const JUMP_RATIO: f32 = 1.5;

/// Repair obvious jumps in `f0` (Hz; `0` = unvoiced).
///
/// For every voiced frame, collect the voiced values (including the frame) in
/// the `±RADIUS` window; when at least 3 voiced values exist and the frame is
/// above `JUMP_RATIO * median` or below `median / JUMP_RATIO`, replace it with
/// the median. Unvoiced frames and frames with too few voiced neighbours stay
/// unchanged.
pub fn repair(f0: &[f32]) -> Vec<f32> {
    let mut out = f0.to_vec();
    for t in 0..f0.len() {
        if f0[t] <= 0.0 {
            continue;
        }
        let lo = t.saturating_sub(RADIUS);
        let hi = (t + RADIUS + 1).min(f0.len());
        let mut nb: Vec<f32> = f0[lo..hi].iter().copied().filter(|v| *v > 0.0).collect();
        if nb.len() < 3 {
            continue;
        }
        nb.sort_by(f32::total_cmp);
        let med = nb[nb.len() / 2];
        if f0[t] > med * JUMP_RATIO || f0[t] * JUMP_RATIO < med {
            out[t] = med;
        }
    }
    out
}
