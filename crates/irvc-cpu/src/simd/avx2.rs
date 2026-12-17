//! AVX2 kernels backing the runtime dispatch in `super`.
//!
//! AVX2 does not imply FMA, so these kernels keep multiply and add separate
//! and require only the `avx2` feature.

use irvc_backend::{BinaryOp, UnaryOp};

use super::avx2_math::{verf, vexp, vsigmoid, vtanh};
use super::{scalar_binary, scalar_unary};

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s)))
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
            i += 8;
        }
        let mut out = hsum256(acc);
        while i < n {
            out += a[i] * b[i];
            i += 1;
        }
        out
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn gemv(a: &[f32], rows: usize, k: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = k;
    for r in 0..rows {
        let row = &a[r * k..r * k + n];
        // SAFETY: the caller guarantees `row`, `x` and `out` spans; tail
        // elements are handled scalar so no load crosses the row end.
        unsafe {
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let av = _mm256_loadu_ps(row.as_ptr().add(i));
                let xv = _mm256_loadu_ps(x.as_ptr().add(i));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(av, xv));
                i += 8;
            }
            let mut sum = hsum256(acc);
            while i < n {
                sum += row[i] * x[i];
                i += 1;
            }
            out[r] = sum;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn axpy(y: &mut [f32], x: &[f32], a: f32) {
    use std::arch::x86_64::*;
    let n = y.len();
    unsafe {
        let va = _mm256_set1_ps(a);
        let mut i = 0usize;
        while i + 8 <= n {
            let yv = _mm256_loadu_ps(y.as_ptr().add(i));
            let xv = _mm256_loadu_ps(x.as_ptr().add(i));
            let r = _mm256_add_ps(yv, _mm256_mul_ps(va, xv));
            _mm256_storeu_ps(y.as_mut_ptr().add(i), r);
            i += 8;
        }
        while i < n {
            y[i] += a * x[i];
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn binary(op: BinaryOp, a: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len();
    unsafe {
        let mut i = 0usize;
        while i + 8 <= n {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            let r = match op {
                BinaryOp::Add => _mm256_add_ps(av, bv),
                BinaryOp::Sub => _mm256_sub_ps(av, bv),
                BinaryOp::Mul => _mm256_mul_ps(av, bv),
                BinaryOp::Div => _mm256_div_ps(av, bv),
                _ => unreachable!("binary_avx2 only handles Add/Sub/Mul/Div"),
            };
            _mm256_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 8;
        }
        while i < n {
            out[i] = scalar_binary(op, a[i], b[i]);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn unary(op: UnaryOp, a: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len();
    unsafe {
        let zero = _mm256_setzero_ps();
        let alpha = match op {
            UnaryOp::LeakyRelu(x) => _mm256_set1_ps(x),
            _ => _mm256_set1_ps(0.0),
        };
        if matches!(op, UnaryOp::Sin) {
            for i in 0..n {
                out[i] = scalar_unary(op, a[i]);
            }
            return;
        }
        let mut i = 0usize;
        while i + 8 <= n {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let r = match op {
                UnaryOp::Neg => _mm256_sub_ps(zero, av),
                UnaryOp::Relu => _mm256_max_ps(av, zero),
                UnaryOp::LeakyRelu(_) => {
                    let mask = _mm256_cmp_ps::<_CMP_LT_OQ>(av, zero);
                    _mm256_blendv_ps(av, _mm256_mul_ps(av, alpha), mask)
                }
                UnaryOp::Exp => vexp(av),
                UnaryOp::Sqrt => _mm256_sqrt_ps(av),
                UnaryOp::Erf => verf(av),
                UnaryOp::Tanh => vtanh(av),
                UnaryOp::Sigmoid => vsigmoid(av),
                UnaryOp::Sin => unreachable!("Sin returns before the vector loop"),
            };
            _mm256_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 8;
        }
        while i < n {
            out[i] = scalar_unary(op, a[i]);
            i += 1;
        }
    }
}
