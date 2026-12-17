//! AVX-512 micro-tile: 8 output rows by 32 columns (two zmm per row).
//!
//! The accumulator array is threaded by value through the accumulate helpers
//! so LLVM keeps all 16 vectors in registers for the whole reduction.

use super::{Tier, TileJob};

pub(crate) const TIER: Tier = Tier { mr: 8, nr: 32 };
const MR: usize = TIER.mr;
const NR: usize = TIER.nr;

type Acc = [[std::arch::x86_64::__m512; 2]; MR];

#[derive(Clone, Copy)]
struct Masks(std::arch::x86_64::__mmask16, std::arch::x86_64::__mmask16);

/// Destination geometry of one micro-tile store.
struct Out<'a> {
    c: &'a mut [f32],
    ldc: usize,
    beta: f32,
}

#[inline]
fn tail_mask(n: usize) -> std::arch::x86_64::__mmask16 {
    (1u32.wrapping_shl(n as u32).wrapping_sub(1)) as u16
}

fn row_pointers(job: &TileJob<'_>) -> [*const f32; MR] {
    let last = job.mr - 1;
    let base = job.a.as_ptr();
    std::array::from_fn(|r| base.wrapping_add(r.min(last) * job.a_row))
}

#[target_feature(enable = "avx512f")]
unsafe fn accum_contig(
    job: &TileJob<'_>,
    rows: &[*const f32; MR],
    mut acc: Acc,
    masks: Masks,
) -> Acc {
    use std::arch::x86_64::*;
    let bp = job.b.as_ptr();
    for g in 0..job.groups {
        for t in 0..job.taps {
            let bptr = bp.wrapping_add(g * job.b_g + t * job.b_row);
            let off = g * job.a_g + t * job.a_k;
            // SAFETY: the caller validated the furthest addressed element;
            // zero masks leave the unread half untouched.
            unsafe {
                let b0 = _mm512_maskz_loadu_ps(masks.0, bptr);
                let b1 = _mm512_maskz_loadu_ps(masks.1, bptr.wrapping_add(16));
                for r in 0..MR {
                    let va = _mm512_set1_ps(*rows[r].add(off));
                    acc[r][0] = _mm512_fmadd_ps(va, b0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(va, b1, acc[r][1]);
                }
            }
        }
    }
    acc
}

#[target_feature(enable = "avx512f")]
unsafe fn accum_stride2(job: &TileJob<'_>, rows: &[*const f32; MR], mut acc: Acc) -> Acc {
    use std::arch::x86_64::*;
    let idx = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    let bp = job.b.as_ptr();
    for g in 0..job.groups {
        for t in 0..job.taps {
            let bptr = bp.wrapping_add(g * job.b_g + t * job.b_row);
            let off = g * job.a_g + t * job.a_k;
            // SAFETY: the caller validated the 64-float load window.
            unsafe {
                let z0 = _mm512_loadu_ps(bptr);
                let z1 = _mm512_loadu_ps(bptr.add(16));
                let z2 = _mm512_loadu_ps(bptr.add(32));
                let z3 = _mm512_loadu_ps(bptr.add(48));
                let b0 = _mm512_permutex2var_ps(z0, idx, z1);
                let b1 = _mm512_permutex2var_ps(z2, idx, z3);
                for r in 0..MR {
                    let va = _mm512_set1_ps(*rows[r].add(off));
                    acc[r][0] = _mm512_fmadd_ps(va, b0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(va, b1, acc[r][1]);
                }
            }
        }
    }
    acc
}

#[target_feature(enable = "avx512f")]
unsafe fn accum_gather(job: &TileJob<'_>, rows: &[*const f32; MR], mut acc: Acc) -> Acc {
    use std::arch::x86_64::*;
    let mut buf = [0.0f32; NR];
    let bp = job.b.as_ptr();
    for g in 0..job.groups {
        for t in 0..job.taps {
            let bptr = bp.wrapping_add(g * job.b_g + t * job.b_row);
            let off = g * job.a_g + t * job.a_k;
            for (j, slot) in buf.iter_mut().take(job.nr).enumerate() {
                // SAFETY: the caller validated every addressed element.
                *slot = unsafe { *bptr.add(j * job.b_col) };
            }
            for slot in buf.iter_mut().take(NR).skip(job.nr) {
                *slot = 0.0;
            }
            // SAFETY: buf is a full NR-float array.
            unsafe {
                let b0 = _mm512_loadu_ps(buf.as_ptr());
                let b1 = _mm512_loadu_ps(buf.as_ptr().add(16));
                for r in 0..MR {
                    let va = _mm512_set1_ps(*rows[r].add(off));
                    acc[r][0] = _mm512_fmadd_ps(va, b0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(va, b1, acc[r][1]);
                }
            }
        }
    }
    acc
}

#[target_feature(enable = "avx512f")]
unsafe fn store_tile(job: &TileJob<'_>, out: Out<'_>, acc: &Acc, masks: Masks) {
    use std::arch::x86_64::*;
    let Out { c, ldc, beta } = out;
    let cp = c.as_mut_ptr();
    let vb = _mm512_set1_ps(beta);
    for (r, row) in acc.iter().enumerate() {
        if r >= job.mr {
            break;
        }
        let row_ptr = cp.wrapping_add(r * ldc);
        // SAFETY: c covers all `mr` rows; masked lanes stay untouched.
        unsafe {
            if beta == 0.0 {
                _mm512_mask_storeu_ps(row_ptr, masks.0, row[0]);
                _mm512_mask_storeu_ps(row_ptr.wrapping_add(16), masks.1, row[1]);
            } else {
                let c0 = _mm512_maskz_loadu_ps(masks.0, row_ptr);
                let c1 = _mm512_maskz_loadu_ps(masks.1, row_ptr.wrapping_add(16));
                _mm512_mask_storeu_ps(row_ptr, masks.0, _mm512_fmadd_ps(vb, c0, row[0]));
                _mm512_mask_storeu_ps(
                    row_ptr.wrapping_add(16),
                    masks.1,
                    _mm512_fmadd_ps(vb, c1, row[1]),
                );
            }
        }
    }
}

/// Accumulate one micro-tile; see [`super::TileJob`] for the addressing.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn tile(job: &TileJob<'_>, c: &mut [f32], ldc: usize, beta: f32) {
    use std::arch::x86_64::*;
    let rows = row_pointers(job);
    let masks = Masks(
        tail_mask(job.nr.min(16)),
        tail_mask(job.nr.saturating_sub(16)),
    );
    // SAFETY: the features and operand spans were validated by the caller.
    unsafe {
        let acc = if job.b_col == 1 {
            accum_contig(job, &rows, [[_mm512_setzero_ps(); 2]; MR], masks)
        } else if job.b_col == 2 && job.nr == NR {
            accum_stride2(job, &rows, [[_mm512_setzero_ps(); 2]; MR])
        } else {
            accum_gather(job, &rows, [[_mm512_setzero_ps(); 2]; MR])
        };
        store_tile(job, Out { c, ldc, beta }, &acc, masks);
    }
}
