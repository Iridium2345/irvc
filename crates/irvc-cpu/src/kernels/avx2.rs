//! AVX2 micro-tile: 4 output rows by 16 columns (two ymm per row).
//!
//! AVX2 does not imply FMA, so the accumulate stays multiply-then-add.

use super::{Tier, TileJob};

pub(crate) const TIER: Tier = Tier { mr: 4, nr: 16 };
const MR: usize = TIER.mr;
const NR: usize = TIER.nr;

type Vec2 = [std::arch::x86_64::__m256; 2];
type Acc = [Vec2; MR];

fn row_pointers(job: &TileJob<'_>) -> [*const f32; MR] {
    let last = job.mr - 1;
    let base = job.a.as_ptr();
    std::array::from_fn(|r| base.wrapping_add(r.min(last) * job.a_row))
}

#[target_feature(enable = "avx2")]
unsafe fn b_pair(job: &TileJob<'_>, bptr: *const f32, buf: &mut [f32; NR]) -> Vec2 {
    use std::arch::x86_64::*;
    // SAFETY: caller validated every addressed element; buf holds NR slots.
    unsafe {
        if job.b_col == 1 && job.nr == NR {
            return [_mm256_loadu_ps(bptr), _mm256_loadu_ps(bptr.add(8))];
        }
        for (j, slot) in buf.iter_mut().take(job.nr).enumerate() {
            *slot = *bptr.add(j * job.b_col);
        }
        for slot in buf.iter_mut().skip(job.nr) {
            *slot = 0.0;
        }
        [
            _mm256_loadu_ps(buf.as_ptr()),
            _mm256_loadu_ps(buf.as_ptr().add(8)),
        ]
    }
}

/// Accumulate one micro-tile; see [`super::TileJob`] for the addressing.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn tile(job: &TileJob<'_>, c: &mut [f32], ldc: usize, beta: f32) {
    use std::arch::x86_64::*;
    let rows = row_pointers(job);
    let mut acc: Acc = [[_mm256_setzero_ps(); 2]; MR];
    let mut buf = [0.0f32; NR];
    // SAFETY: features and operand spans were validated by the caller.
    unsafe {
        for g in 0..job.groups {
            for t in 0..job.taps {
                let bptr = job.b.as_ptr().wrapping_add(g * job.b_g + t * job.b_row);
                let bv = b_pair(job, bptr, &mut buf);
                let off = g * job.a_g + t * job.a_k;
                for (arow, slot) in rows.iter().zip(acc.iter_mut()) {
                    let va = _mm256_set1_ps(*arow.add(off));
                    slot[0] = _mm256_add_ps(slot[0], _mm256_mul_ps(va, bv[0]));
                    slot[1] = _mm256_add_ps(slot[1], _mm256_mul_ps(va, bv[1]));
                }
            }
        }
        let cp = c.as_mut_ptr();
        let mut tmp = [0.0f32; NR];
        for (r, row_acc) in acc.iter().enumerate() {
            if r >= job.mr {
                break;
            }
            let row = cp.wrapping_add(r * ldc);
            if job.nr == NR && beta == 0.0 {
                _mm256_storeu_ps(row, row_acc[0]);
                _mm256_storeu_ps(row.add(8), row_acc[1]);
                continue;
            }
            _mm256_storeu_ps(tmp.as_mut_ptr(), row_acc[0]);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), row_acc[1]);
            for (j, &v) in tmp.iter().enumerate().take(job.nr) {
                *row.add(j) = if beta == 0.0 {
                    v
                } else {
                    beta * *row.add(j) + v
                };
            }
        }
    }
}
