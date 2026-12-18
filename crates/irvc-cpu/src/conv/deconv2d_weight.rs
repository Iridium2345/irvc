//! Packed phase weights for the 2-D transposed convolution.
//!
//! The ONNX layout is `[cin, cout, kh, kw]`, so the taps of one input channel
//! are `kw`-strided rows in `ws`; gathering them one output channel at a time
//! writes a contiguous `k_len` run per channel, which is what the product
//! reads (`a_row = k_len`). The packed block is cached per process by weight
//! content and phase geometry.

use std::sync::Arc;

use super::deconv2d_job::{Geom, Phase};
use super::pack_cache::{PackKey, get_or_pack};

/// Phase weights `[cout_g, K]`, `K = cin_pg * taps_h * taps_w`.
pub(super) fn phase_weights(g: &Geom<'_>, gi: usize, ph: &Phase) -> Arc<Vec<f32>> {
    let k_len = g.cin_pg * ph.taps_h.len() * ph.taps_w.len();
    let key = PackKey::new(2, g.ws, key_dims(g, gi, ph));
    get_or_pack(key, g.ws, || build(g, gi, ph, k_len))
}

/// Geometry part of the cache key: group, kernel/group sizes, the per-axis tap
/// counts and per-axis tap tags. The per-axis split matters: the same flat tap
/// sequence with a different split packs different weight blocks.
fn key_dims(g: &Geom<'_>, gi: usize, ph: &Phase) -> [usize; 10] {
    let mut tag_h: u64 = 0;
    for t in &ph.taps_h {
        tag_h = tag_h.wrapping_mul(1_000_003).wrapping_add(t.ki as u64);
    }
    let mut tag_w: u64 = 0;
    for t in &ph.taps_w {
        tag_w = tag_w.wrapping_mul(1_000_003).wrapping_add(t.ki as u64);
    }
    [
        gi,
        ph.ph,
        ph.pw,
        g.cout_g,
        g.cin_pg,
        g.kh,
        g.kw,
        ph.taps_h.len(),
        ph.taps_w.len(),
        tag_h.wrapping_mul(1_000_003).wrapping_add(tag_w) as usize,
    ]
}

fn build(g: &Geom<'_>, gi: usize, ph: &Phase, k_len: usize) -> Vec<f32> {
    let (th, tw) = (ph.taps_h.len(), ph.taps_w.len());
    let cout_g = g.cout_g;
    let mut wp = vec![0.0f32; cout_g * k_len];
    let khw = g.kh * g.kw;
    let taps: Vec<(usize, usize)> = ph
        .taps_h
        .iter()
        .flat_map(|th_| ph.taps_w.iter().map(move |tw_| (th_.ki, tw_.ki)))
        .collect();
    for co in 0..cout_g {
        let dst = &mut wp[co * k_len..(co + 1) * k_len];
        for ci in 0..g.cin_pg {
            let ci_g = gi * g.cin_pg + ci;
            let base = (ci_g * cout_g + co) * khw;
            let out = &mut dst[ci * th * tw..][..th * tw];
            for (o, &(ki, kj)) in out.iter_mut().zip(&taps) {
                *o = g.ws[base + ki * g.kw + kj];
            }
        }
    }
    wp
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv::deconv2d_job::{Geom, Phase, Tap};
    use crate::conv::pack_cache;

    fn geom<'a>(ws: &'a [f32]) -> Geom<'a> {
        Geom {
            xs: &[],
            ws,
            cin: 1,
            cout: 1,
            cout_g: 1,
            cin_pg: 1,
            h: 1,
            wd: 1,
            out_h: 1,
            out_w: 1,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
        }
    }

    fn tap(ki: usize) -> Tap {
        Tap { ki, off: 0 }
    }

    /// Two phases whose concatenated tap list is `[0, 1, 2]` but split as
    /// `taps_h=[0], taps_w=[1,2]` vs `taps_h=[0,1], taps_w=[2]` must not share
    /// a packed-weight cache entry.
    #[test]
    fn axis_split_distinguishes_packed_weights() {
        let ws: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        let g = geom(&ws);
        let a = Phase {
            ph: 0,
            pw: 0,
            a_h: 1,
            a_w: 1,
            taps_h: vec![tap(0)],
            taps_w: vec![tap(1), tap(2)],
        };
        let b = Phase {
            ph: 0,
            pw: 0,
            a_h: 1,
            a_w: 1,
            taps_h: vec![tap(0), tap(1)],
            taps_w: vec![tap(2)],
        };
        pack_cache::clear();
        let wa = phase_weights(&g, 0, &a);
        let wb = phase_weights(&g, 0, &b);
        assert_eq!(&wa[..], [2.0, 3.0], "a reads ws[1], ws[2]");
        assert_eq!(&wb[..], [3.0, 6.0], "b reads ws[2], ws[5]");
    }
}
