//! Register-blocked micro-tiles shared by the CPU matmul and conv kernels.
//!
//! A job sums `C[r, j] += sum_{g, t} A[r, g, t] * B[g, t, j]` where every
//! operand stride is caller supplied, so one tile serves matmul, conv1d and
//! conv_transpose1d without materializing im2col buffers.

use irvc_core::{Error, Result};

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512;
pub(crate) mod narrow;
#[cfg(all(test, target_arch = "x86_64"))]
mod narrow_tests;
pub(crate) mod scalar;
#[cfg(all(test, target_arch = "x86_64"))]
mod tests;
pub(crate) mod wide;
#[cfg(all(test, target_arch = "x86_64"))]
mod wide_tests;

/// Micro-tile shape of the active SIMD tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier {
    pub mr: usize,
    pub nr: usize,
}

/// Operand geometry of one micro-tile accumulation.
pub struct TileJob<'a> {
    /// Valid output rows, in `1..=tier().mr`.
    pub mr: usize,
    /// Valid output columns, in `1..=tier().nr`.
    pub nr: usize,
    pub groups: usize,
    pub taps: usize,
    /// `A[r, g, t]` is `a[r * a_row + g * a_g + t * a_k]`.
    pub a: &'a [f32],
    pub a_row: usize,
    pub a_g: usize,
    pub a_k: usize,
    /// `B[g, t, j]` is `b[g * b_g + t * b_row + j * b_col]`.
    pub b: &'a [f32],
    pub b_g: usize,
    pub b_row: usize,
    pub b_col: usize,
}

impl TileJob<'_> {
    fn a_last(&self) -> usize {
        (self.mr - 1) * self.a_row + (self.groups - 1) * self.a_g + (self.taps - 1) * self.a_k
    }

    fn b_last(&self) -> usize {
        (self.groups - 1) * self.b_g + (self.taps - 1) * self.b_row + (self.nr - 1) * self.b_col
    }
}

/// SIMD tier chosen from runtime CPU features.
pub fn tier() -> Tier {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return avx512::TIER;
        }
        if is_x86_feature_detected!("avx2") {
            return avx2::TIER;
        }
    }
    scalar::TIER
}

/// Accumulate one micro-tile into `c` (row stride `ldc`), scaling the existing
/// `c` by `beta` first.
pub fn tile(job: &TileJob<'_>, c: &mut [f32], ldc: usize, beta: f32) -> Result<()> {
    if job.mr == 0 || job.nr == 0 || job.groups == 0 || job.taps == 0 {
        return Err(Error::shape("tile job has an empty dimension"));
    }
    let tier = tier();
    if job.mr > tier.mr || job.nr > tier.nr {
        return Err(Error::shape(format!(
            "tile job {}x{} exceeds tier {}x{}",
            job.mr, job.nr, tier.mr, tier.nr
        )));
    }
    // The stride-2 AVX-512 path loads one element past the last column.
    let over = usize::from(job.b_col == 2 && job.nr == tier.nr);
    if job.a.len() <= job.a_last() || job.b.len() <= job.b_last() + over {
        return Err(Error::shape("tile job operand out of bounds"));
    }
    if c.len() < (job.mr - 1) * ldc + job.nr {
        return Err(Error::shape("tile job output out of bounds"));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if tier.mr == avx512::TIER.mr {
            // SAFETY: avx512f was detected for this tier; operand spans are
            // validated above, so every load/store is in bounds.
            unsafe { avx512::tile(job, c, ldc, beta) };
            return Ok(());
        }
        if tier.mr == avx2::TIER.mr {
            // SAFETY: avx2 was detected for this tier; operand spans are
            // validated above, so every load/store is in bounds.
            unsafe { avx2::tile(job, c, ldc, beta) };
            return Ok(());
        }
    }
    scalar::tile(job, c, ldc, beta);
    Ok(())
}
