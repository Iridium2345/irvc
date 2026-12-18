//! Narrow micro-tile for products whose right operand has at most 8 columns.
//!
//! The default micro-tile is 8x32: on an 8-column product it issues the full
//! 32-lane width with three quarters of the lanes masked off, and the rmvpe
//! 512->512 3x3 conv (n_pos=8, 31 nodes) is bound by that wasted work. An 8x8
//! AVX2 tile keeps eight row accumulators in ymm registers and reads one
//! 8-column strip of the panel per reduction step. Callers check
//! [`available`] first; out-of-range columns are masked so any `1..=8`
//! column count is supported.

use irvc_core::{Error, Result};

/// Micro-tile height of the narrow tile.
pub(crate) const MR: usize = 8;
/// Micro-tile width of the narrow tile.
pub(crate) const NR: usize = 8;

/// Plain row-major geometry of one narrow micro-tile: `A[r, kk]` at
/// `a[r * a_row + kk]`, `B[kk, j]` at `b[kk * b_row + j]`, output row stride
/// `ldc`.
pub(crate) struct NarrowJob<'a> {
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

/// Whether the active CPU has the AVX2+FMA features the narrow tile needs.
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn validate(job: &NarrowJob<'_>, c: &[f32], ldc: usize) -> Result<()> {
    if job.k == 0 || job.mr == 0 || job.nr == 0 {
        return Err(Error::shape("narrow tile has an empty dimension"));
    }
    if job.mr > MR || job.nr > NR {
        return Err(Error::shape(format!(
            "narrow tile {}x{} exceeds {}x{}",
            job.mr, job.nr, MR, NR
        )));
    }
    let a_last = (job.mr - 1) * job.a_row + job.k - 1;
    let b_last = (job.k - 1) * job.b_row + job.nr - 1;
    if job.a.len() <= a_last || job.b.len() <= b_last {
        return Err(Error::shape("narrow tile operand out of bounds"));
    }
    if c.len() < (job.mr - 1) * ldc + job.nr {
        return Err(Error::shape("narrow tile output out of bounds"));
    }
    Ok(())
}

/// Compute one narrow micro-tile into `c` (row stride `ldc`), overwriting it.
pub(crate) fn tile(job: &NarrowJob<'_>, c: &mut [f32], ldc: usize) -> Result<()> {
    validate(job, c, ldc)?;
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `available` reports avx2+fma and `validate` bounds all spans.
        unsafe { avx2::tile(job, c, ldc) };
        Ok(())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Err(Error::backend("narrow tile requires avx2+fma"))
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{MR, NR, NarrowJob};

    fn column_mask(nr: usize) -> __m256i {
        let lanes: [i32; NR] = std::array::from_fn(|j| if j < nr { -1 } else { 0 });
        // SAFETY: `lanes` is a full NR-element array.
        unsafe { _mm256_loadu_si256(lanes.as_ptr() as *const __m256i) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn load_strip<const FULL: bool>(ptr: *const f32, mask: __m256i) -> __m256 {
        if FULL {
            // SAFETY: full-width callers validated NR readable floats.
            unsafe { _mm256_loadu_ps(ptr) }
        } else {
            // SAFETY: masked lanes past `nr` are never read.
            unsafe { _mm256_maskload_ps(ptr, mask) }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn store_strip<const FULL: bool>(ptr: *mut f32, mask: __m256i, v: __m256) {
        if FULL {
            // SAFETY: full-width callers validated NR writable floats.
            unsafe { _mm256_storeu_ps(ptr, v) };
        } else {
            // SAFETY: masked lanes past `nr` stay untouched.
            unsafe { _mm256_maskstore_ps(ptr, mask, v) };
        }
    }

    /// Accumulate `MR` rows against the panel and store the tile, with `FULL`
    /// selecting unmasked NR-wide loads. Accumulators and their stores stay in
    /// one function so LLVM keeps all eight vectors in ymm registers.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run<const FULL: bool>(job: &NarrowJob<'_>, c: &mut [f32], ldc: usize, mask: __m256i) {
        let bp = job.b.as_ptr();
        let ap = job.a.as_ptr();
        let mut acc = [_mm256_setzero_ps(); MR];
        for kk in 0..job.k {
            // SAFETY: `validate` confirmed every addressed element of B.
            let bv = unsafe { load_strip::<FULL>(bp.add(kk * job.b_row), mask) };
            for (r, slot) in acc.iter_mut().enumerate().take(job.mr) {
                // SAFETY: `validate` confirmed `job.mr` rows of A up to `k`.
                let av = unsafe { _mm256_set1_ps(*ap.add(r * job.a_row + kk)) };
                *slot = _mm256_fmadd_ps(av, bv, *slot);
            }
        }
        let cp = c.as_mut_ptr();
        for (r, slot) in acc.iter().enumerate().take(job.mr) {
            // SAFETY: `validate` confirmed `job.mr` output rows of `job.nr` columns.
            unsafe { store_strip::<FULL>(cp.add(r * ldc), mask, *slot) };
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn tile(job: &NarrowJob<'_>, c: &mut [f32], ldc: usize) {
        let mask = column_mask(job.nr);
        if job.nr == NR {
            unsafe { run::<true>(job, c, ldc, mask) };
        } else {
            unsafe { run::<false>(job, c, ldc, mask) };
        }
    }
}
