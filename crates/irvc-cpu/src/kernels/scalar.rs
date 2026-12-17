//! Scalar micro-tile tier: also the reference used by the SIMD parity tests.

use super::{Tier, TileJob};

pub(crate) const TIER: Tier = Tier { mr: 2, nr: 4 };

/// Accumulate one micro-tile into `c` with `c_len` rows spaced `ldc` apart.
pub(crate) fn tile(job: &TileJob<'_>, c: &mut [f32], ldc: usize, beta: f32) {
    for r in 0..job.mr {
        for j in 0..job.nr {
            let mut acc = 0.0f32;
            for g in 0..job.groups {
                for t in 0..job.taps {
                    let a = job.a[r * job.a_row + g * job.a_g + t * job.a_k];
                    let b = job.b[g * job.b_g + t * job.b_row + j * job.b_col];
                    acc += a * b;
                }
            }
            let o = &mut c[r * ldc + j];
            *o = if beta == 0.0 { acc } else { *o * beta + acc };
        }
    }
}
