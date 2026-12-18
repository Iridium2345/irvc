//! Patch packing for the 2-D Conv implicit GEMM.
//!
//! A panel holds `K = cin_g * kh * kw` rows of `cn` output positions: row `k`
//! carries the input tap of reduction index `k` for each position in the
//! chunk, zero outside the input bounds.

use crate::par::par_rows;

/// Panel buffer cap in floats (16 MiB): a conv whose packed taps fit one
/// panel takes the direct-write path (the product writes `y` in place), which
/// measured ~20% faster than the chunked path on the rmvpe shapes. Wider
/// panels split the output positions into chunks bounded by the scratch.
const PANEL_CAP: usize = 1 << 22;

/// One `(batch, group)` slice of a 2-D convolution viewed as a GEMM.
pub(super) struct Geom<'a> {
    pub x_ch: &'a [f32],
    pub w: &'a [f32],
    pub cout: usize,
    pub cin_g: usize,
    pub h: usize,
    pub wd: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub k2: (usize, usize),
    pub stride: (usize, usize),
    pub pad: (usize, usize),
    pub dil: (usize, usize),
}

impl Geom<'_> {
    pub(super) fn k(&self) -> usize {
        self.cin_g * self.k2.0 * self.k2.1
    }

    pub(super) fn n_pos(&self) -> usize {
        self.out_h * self.out_w
    }
}

/// Pack row `k` of the panel: the input taps of reduction index `k` for
/// output positions `p0..p0 + row.len()`, zero outside the input bounds.
fn pack_row(g: &Geom<'_>, k: usize, row: &mut [f32], p0: usize) {
    let (kh, kw) = g.k2;
    let ci = k / (kh * kw);
    let rem = k % (kh * kw);
    let (ki, kj) = (rem / kw, rem % kw);
    row.fill(0.0);
    let ch = &g.x_ch[ci * g.h * g.wd..][..g.h * g.wd];
    let base = (kj * g.dil.1) as isize - g.pad.1 as isize;
    let mut p = p0;
    let end = p0 + row.len();
    while p < end {
        let oh = p / g.out_w;
        let ow = p % g.out_w;
        let run = (g.out_w - ow).min(end - p);
        let dst = &mut row[p - p0..p - p0 + run];
        let ih = (oh * g.stride.0 + ki * g.dil.0) as isize - g.pad.0 as isize;
        if ih >= 0 && (ih as usize) < g.h {
            let xrow = &ch[ih as usize * g.wd..][..g.wd];
            if g.stride.1 == 1 {
                let lo = (ow as isize + base).max(0);
                let hi = (ow as isize + run as isize + base).min(g.wd as isize);
                if hi > lo {
                    let j0 = (lo - ow as isize - base) as usize;
                    let n = (hi - lo) as usize;
                    dst[j0..j0 + n].copy_from_slice(&xrow[lo as usize..lo as usize + n]);
                }
            } else {
                for (j, slot) in dst.iter_mut().enumerate() {
                    let iw = ((ow + j) * g.stride.1) as isize + base;
                    if iw >= 0 && (iw as usize) < g.wd {
                        *slot = xrow[iw as usize];
                    }
                }
            }
        }
        p += run;
    }
}

/// Fill the `K x cn` panel for output positions `p0..p0 + cn`.
pub(super) fn pack_panel(g: &Geom<'_>, panel: &mut [f32], cn: usize, p0: usize) {
    par_rows(panel, cn, |k, row| pack_row(g, k, row, p0));
}

/// Position chunk width for reduction length `k`.
pub(super) fn chunk_len(k: usize, n_pos: usize) -> usize {
    PANEL_CAP
        .checked_div(k)
        .map(|n| n.max(1).min(n_pos))
        .unwrap_or(n_pos)
}

/// Bias-only output rows when the reduction length is zero.
pub(super) fn fill_bias(y: &mut [f32], bias: Option<&[f32]>, n_pos: usize) {
    if let Some(bs) = bias {
        for (co, row) in y.chunks_mut(n_pos).enumerate() {
            row.fill(bs[co]);
        }
    }
}
