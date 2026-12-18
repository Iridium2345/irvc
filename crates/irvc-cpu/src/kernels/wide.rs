//! Wide micro-tile for skinny products: up to 2 output rows by 128 columns.
//!
//! The default micro-tile reads a 32-column (128 B) strip of `B` per reduction
//! step. On this part a 128 B strip at a 3 KB row stride streams at ~10 GB/s
//! from DRAM while a 128-column (512 B) strip reaches ~27-30 GB/s, and a
//! skinny product is bound by streaming `B`. This tile keeps the same
//! row-major operand addressing with `b_col == 1`, `a_k == 1` and lets
//! `gemm::skinny` hand it 128-column strips. It requires AVX-512; callers
//! check [`available`] first.

use irvc_core::{Error, Result};

/// Micro-tile height of the wide tile.
pub(crate) const MR: usize = 2;
/// Micro-tile width of the wide tile.
pub(crate) const NR: usize = 128;

/// Plain row-major geometry of one wide micro-tile: `A[r, kk]` at
/// `a[r * a_row + kk]`, `B[kk, j]` at `b[kk * b_row + j]`, output row stride
/// `ldc`.
pub(crate) struct WideJob<'a> {
    pub a: &'a [f32],
    pub a_row: usize,
    pub b: &'a [f32],
    pub b_row: usize,
    pub k: usize,
    /// Valid output rows in `1..=MR`.
    pub mr: usize,
    /// Valid output columns in `1..=NR`.
    pub nr: usize,
}

/// Whether the active CPU has the AVX-512 feature the wide tile needs.
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn validate(job: &WideJob<'_>, c: &[f32], ldc: usize) -> Result<()> {
    if job.k == 0 || job.mr == 0 || job.nr == 0 {
        return Err(Error::shape("wide tile has an empty dimension"));
    }
    if job.mr > MR || job.nr > NR {
        return Err(Error::shape(format!(
            "wide tile {}x{} exceeds {}x{}",
            job.mr, job.nr, MR, NR
        )));
    }
    let a_last = (job.mr - 1) * job.a_row + job.k - 1;
    let b_last = (job.k - 1) * job.b_row + job.nr - 1;
    if job.a.len() <= a_last || job.b.len() <= b_last {
        return Err(Error::shape("wide tile operand out of bounds"));
    }
    if c.len() < (job.mr - 1) * ldc + job.nr {
        return Err(Error::shape("wide tile output out of bounds"));
    }
    Ok(())
}

/// Accumulate `c = beta * c + A * B` for one wide micro-tile. `TWO` picks the
/// two-row register blocking; `c` holds `job.mr` rows of stride `ldc`.
pub(crate) fn tile(job: &WideJob<'_>, c: &mut [f32], ldc: usize, beta: f32) -> Result<()> {
    validate(job, c, ldc)?;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `available` reports avx512f and `validate` bounds all spans.
        unsafe {
            if job.mr == MR {
                avx512::tile::<true>(job, c, ldc, beta);
            } else {
                avx512::tile::<false>(job, c, ldc, beta);
            }
        }
        Ok(())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Err(Error::backend("wide tile requires avx512f"))
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    use super::{NR, WideJob};

    type Acc = [[__m512; 8]; 2];

    fn tail_mask(n: usize) -> __mmask16 {
        (1u32.wrapping_shl(n as u32).wrapping_sub(1)) as u16
    }

    /// Full-width strip: eight unmasked 16-lane loads of `B` per step.
    #[target_feature(enable = "avx512f")]
    unsafe fn accum_full<const TWO: bool>(job: &WideJob<'_>, mut acc: Acc) -> Acc {
        let ap = job.a.as_ptr();
        let bp = job.b.as_ptr();
        for kk in 0..job.k {
            // SAFETY: `validate` confirmed the furthest addressed element.
            let bptr = unsafe { bp.add(kk * job.b_row) };
            let a0 = unsafe { *ap.add(kk) };
            let a1 = if TWO {
                unsafe { *ap.add(job.a_row + kk) }
            } else {
                a0
            };
            let v0 = _mm512_set1_ps(a0);
            let v1 = _mm512_set1_ps(a1);
            let [row0, row1] = &mut acc;
            for (j, (c0, c1)) in row0.iter_mut().zip(row1.iter_mut()).enumerate() {
                // SAFETY: the strip is `NR` columns starting at `bptr`.
                let b = unsafe { _mm512_loadu_ps(bptr.add(16 * j)) };
                *c0 = _mm512_fmadd_ps(v0, b, *c0);
                if TWO {
                    *c1 = _mm512_fmadd_ps(v1, b, *c1);
                }
            }
        }
        acc
    }

    /// Tail strip: masked loads cover only the valid columns of `job.nr`.
    #[target_feature(enable = "avx512f")]
    unsafe fn accum_masked<const TWO: bool>(
        job: &WideJob<'_>,
        masks: &[__mmask16; 8],
        mut acc: Acc,
    ) -> Acc {
        let ap = job.a.as_ptr();
        let bp = job.b.as_ptr();
        for kk in 0..job.k {
            // SAFETY: `validate` confirmed every element in `job.nr` columns.
            let bptr = unsafe { bp.add(kk * job.b_row) };
            let a0 = unsafe { *ap.add(kk) };
            let a1 = if TWO {
                unsafe { *ap.add(job.a_row + kk) }
            } else {
                a0
            };
            let v0 = _mm512_set1_ps(a0);
            let v1 = _mm512_set1_ps(a1);
            let [row0, row1] = &mut acc;
            let cols = masks.iter().zip(row0.iter_mut().zip(row1.iter_mut()));
            for (j, (m, (c0, c1))) in cols.enumerate() {
                if *m == 0 {
                    break;
                }
                // SAFETY: masked zeroing loads leave lanes past `nr` untouched.
                let b = unsafe { _mm512_maskz_loadu_ps(*m, bptr.add(16 * j)) };
                *c0 = _mm512_fmadd_ps(v0, b, *c0);
                if TWO {
                    *c1 = _mm512_fmadd_ps(v1, b, *c1);
                }
            }
        }
        acc
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn store_row(row: *mut f32, acc: &[__m512; 8], masks: &[__mmask16; 8], beta: f32) {
        let vb = _mm512_set1_ps(beta);
        for (j, (m, slot)) in masks.iter().zip(acc.iter()).enumerate() {
            let m = *m;
            if m == 0 {
                break;
            }
            // SAFETY: `validate` confirmed the valid columns of every row.
            let ptr = unsafe { row.add(16 * j) };
            if beta == 0.0 {
                unsafe { _mm512_mask_storeu_ps(ptr, m, *slot) };
            } else {
                // SAFETY: `ptr` covers the valid columns of this row.
                unsafe {
                    let c0 = _mm512_maskz_loadu_ps(m, ptr);
                    _mm512_mask_storeu_ps(ptr, m, _mm512_fmadd_ps(vb, c0, *slot));
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn tile<const TWO: bool>(
        job: &WideJob<'_>,
        c: &mut [f32],
        ldc: usize,
        beta: f32,
    ) {
        let masks: [__mmask16; 8] =
            std::array::from_fn(|j| tail_mask(job.nr.saturating_sub(16 * j).min(16)));
        let zero = [[_mm512_setzero_ps(); 8]; 2];
        let acc = if job.nr == NR {
            unsafe { accum_full::<TWO>(job, zero) }
        } else {
            unsafe { accum_masked::<TWO>(job, &masks, zero) }
        };
        let cp = c.as_mut_ptr();
        unsafe {
            store_row(cp, &acc[0], &masks, beta);
            if TWO {
                store_row(cp.add(ldc), &acc[1], &masks, beta);
            }
        }
    }
}
