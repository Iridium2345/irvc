//! Crossfade helpers for overlap-save hop boundaries.

/// Crossfade span: previous window's tail and the current chunk's head, both
/// at most `hop` and `ctx` long.
pub fn crossfade_len(w: usize, hop: usize, ctx: usize) -> usize {
    let avail = w.saturating_sub(ctx + hop);
    ctx.min(hop).min(avail)
}

/// Blend `chunk[..f]` with the previous window's tail: weight `i / f` moves
/// from the previous value to the current one. Equal samples stay exact (no
/// rounding when the two windows already agree).
pub fn blend_crossfade(chunk: &mut [f32], prev: &[f32], f: usize) {
    for i in 0..f {
        if prev[i] != chunk[i] {
            let t = i as f32 / f as f32;
            chunk[i] = prev[i] * (1.0 - t) + chunk[i] * t;
        }
    }
}
