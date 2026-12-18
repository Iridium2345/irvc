//! Phase decomposition and work-unit driver for the 2-D ConvTranspose kernel.
//!
//! Output pixels split into `sh * sw` phases `(oh mod sh, ow mod sw)`. Within
//! one phase every tap `(ki, kj)` lands on the same congruence class, so the
//! phase is a dense product of the `[cout_g, K]` phase weights against a
//! `K x (A*B)` panel gathered from the input at the tap offsets
//! `off = (phase + pad - ki * dil) / stride`.

use irvc_backend::ConvTransposeAttr;
use irvc_core::Result;

use crate::gemm::{Product, dense_product};
use crate::par::par_rows;

#[derive(Clone)]
pub(super) struct Tap {
    pub(super) ki: usize,
    pub(super) off: isize,
}

/// One axis of a transposed convolution: which taps land on a phase.
struct AxisSpec {
    pad: usize,
    dil: usize,
    k: usize,
    stride: usize,
    out: usize,
}

pub(super) struct Phase {
    ph: usize,
    pw: usize,
    a_h: usize,
    a_w: usize,
    taps_h: Vec<Tap>,
    taps_w: Vec<Tap>,
}

impl Phase {
    fn npos(&self) -> usize {
        self.a_h * self.a_w
    }
}

/// Operand geometry of one 2-D transposed convolution.
pub(super) struct Geom<'a> {
    pub(super) xs: &'a [f32],
    pub(super) ws: &'a [f32],
    pub(super) cin: usize,
    pub(super) cout: usize,
    pub(super) cout_g: usize,
    pub(super) cin_pg: usize,
    pub(super) h: usize,
    pub(super) wd: usize,
    pub(super) out_h: usize,
    pub(super) out_w: usize,
    pub(super) kh: usize,
    pub(super) kw: usize,
    pub(super) sh: usize,
    pub(super) sw: usize,
}

fn phase_taps(ph: usize, spec: &AxisSpec) -> (Vec<Tap>, usize) {
    let mut taps = Vec::new();
    for ki in 0..spec.k {
        let num = ph as isize + spec.pad as isize - (ki * spec.dil) as isize;
        if num % spec.stride as isize != 0 {
            continue;
        }
        taps.push(Tap {
            ki,
            off: num / spec.stride as isize,
        });
    }
    let a_n = if ph < spec.out {
        (spec.out - ph).div_ceil(spec.stride)
    } else {
        0
    };
    (taps, a_n)
}

pub(super) fn phases(g: &Geom<'_>, a: &ConvTransposeAttr) -> Vec<Phase> {
    let hs = AxisSpec {
        pad: a.pads[0],
        dil: a.dilations[0],
        k: g.kh,
        stride: g.sh,
        out: g.out_h,
    };
    let ws = AxisSpec {
        pad: a.pads[1],
        dil: a.dilations[1],
        k: g.kw,
        stride: g.sw,
        out: g.out_w,
    };
    let mut out = Vec::new();
    for ph in 0..g.sh {
        let (taps_h, a_h) = phase_taps(ph, &hs);
        for pw in 0..g.sw {
            let (taps_w, a_w) = phase_taps(pw, &ws);
            out.push(Phase {
                ph,
                pw,
                a_h,
                a_w,
                taps_h: taps_h.clone(),
                taps_w,
            });
        }
    }
    out
}

/// One `(batch, group, phase)` unit of work.
pub(super) struct Job<'a, 'b> {
    pub(super) g: &'a Geom<'b>,
    pub(super) ni: usize,
    pub(super) gi: usize,
    pub(super) ph: &'a Phase,
}

impl Job<'_, '_> {
    fn k_len(&self) -> usize {
        self.g.cin_pg * self.ph.taps_h.len() * self.ph.taps_w.len()
    }

    /// Phase weights `[cout_g, K]`, `K = cin_pg * taps_h * taps_w`.
    ///
    /// The ONNX layout is `[cin, cout, kh, kw]`, so the taps of one input
    /// channel are `kw`-strided rows in `ws`; gathering them one output
    /// channel at a time writes a contiguous `k_len` run per channel, which is
    /// what the product reads (`a_row = k_len`).
    fn weights(&self) -> Vec<f32> {
        let (th, tw) = (self.ph.taps_h.len(), self.ph.taps_w.len());
        let (cout_g, k_len) = (self.g.cout_g, self.k_len());
        let mut wp = vec![0.0f32; cout_g * k_len];
        let khw = self.g.kh * self.g.kw;
        let taps: Vec<(usize, usize)> = self
            .ph
            .taps_h
            .iter()
            .flat_map(|th_| self.ph.taps_w.iter().map(move |tw_| (th_.ki, tw_.ki)))
            .collect();
        let cin_pg = self.g.cin_pg;
        for co in 0..cout_g {
            let dst = &mut wp[co * k_len..(co + 1) * k_len];
            for ci in 0..cin_pg {
                let ci_g = self.gi * cin_pg + ci;
                let base = (ci_g * cout_g + co) * khw;
                let out = &mut dst[ci * th * tw..][..th * tw];
                for (o, &(ki, kj)) in out.iter_mut().zip(&taps) {
                    *o = self.g.ws[base + ki * self.g.kw + kj];
                }
            }
        }
        wp
    }

    fn fill_row(&self, row: usize, dst: &mut [f32]) {
        let g = self.g;
        let (th, tw) = (self.ph.taps_h.len(), self.ph.taps_w.len());
        let ci = row / (th * tw);
        let rem = row % (th * tw);
        let t_h = &self.ph.taps_h[rem / tw];
        let t_w = &self.ph.taps_w[rem % tw];
        let ch = (self.ni * g.cin + self.gi * g.cin_pg + ci) * g.h * g.wd;
        let src = &g.xs[ch..ch + g.h * g.wd];
        let aw = self.ph.a_w;
        for a in 0..self.ph.a_h {
            let ih = a as isize + t_h.off;
            if ih < 0 || ih as usize >= g.h {
                continue;
            }
            let lo = (-t_w.off).max(0) as usize;
            let hi = ((g.wd as isize - t_w.off).min(aw as isize)).max(0) as usize;
            if hi > lo {
                let s0 = (lo as isize + t_w.off) as usize;
                let xrow = &src[ih as usize * g.wd..][..g.wd];
                dst[a * aw + lo..a * aw + hi].copy_from_slice(&xrow[s0..s0 + (hi - lo)]);
            }
        }
    }

    fn panel(&self) -> Vec<f32> {
        let npos = self.ph.npos();
        let mut panel = vec![0.0f32; self.k_len() * npos];
        par_rows(&mut panel, npos, |row, dst| self.fill_row(row, dst));
        panel
    }

    fn scatter(&self, y: &mut [f32], tmp: &[f32]) {
        let g = self.g;
        let npos = self.ph.npos();
        for co in 0..g.cout_g {
            let ybase = (self.ni * g.cout + self.gi * g.cout_g + co) * g.out_h * g.out_w;
            for a in 0..self.ph.a_h {
                let oh = self.ph.ph + a * g.sh;
                for b in 0..self.ph.a_w {
                    let ow = self.ph.pw + b * g.sw;
                    y[ybase + oh * g.out_w + ow] += tmp[co * npos + a * self.ph.a_w + b];
                }
            }
        }
    }

    pub(super) fn run(&self, y: &mut [f32]) -> Result<()> {
        if self.ph.a_h == 0 || self.ph.a_w == 0 || self.ph.taps_h.is_empty() {
            return Ok(());
        }
        if self.ph.taps_w.is_empty() {
            return Ok(());
        }
        let wp = self.weights();
        let panel = self.panel();
        let npos = self.ph.npos();
        let mut tmp = vec![0.0f32; self.g.cout_g * npos];
        let p = Product {
            a: &wp,
            a_row: self.k_len(),
            a_k: 1,
            b: &panel,
            b_row: npos,
            b_col: 1,
            m: self.g.cout_g,
            n: npos,
            k: self.k_len(),
        };
        dense_product(&p, &mut tmp)?;
        self.scatter(y, &tmp);
        Ok(())
    }
}
