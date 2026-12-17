//! AVX2 kernels for scalar-operand binary ops and row sum.

use std::arch::x86_64::*;

use irvc_backend::BinaryOp;

use super::scalar_binary;

#[target_feature(enable = "avx2")]
unsafe fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s)))
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn binary_scalar(op: BinaryOp, a: &[f32], b: f32, out: &mut [f32]) {
    unsafe {
        let n = a.len();
        let fast_pow = matches!(b, 0.0 | 0.5 | 1.0 | 2.0);
        if matches!(op, BinaryOp::Mod) || (matches!(op, BinaryOp::Pow) && !fast_pow) {
            for i in 0..n {
                out[i] = scalar_binary(op, a[i], b);
            }
            return;
        }
        let vb = _mm256_set1_ps(b);
        let one = _mm256_set1_ps(1.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let r = match op {
                BinaryOp::Add => _mm256_add_ps(av, vb),
                BinaryOp::Sub => _mm256_sub_ps(av, vb),
                BinaryOp::Mul => _mm256_mul_ps(av, vb),
                BinaryOp::Div => _mm256_div_ps(av, vb),
                BinaryOp::Pow => {
                    if b == 2.0 {
                        _mm256_mul_ps(av, av)
                    } else if b == 0.5 {
                        _mm256_sqrt_ps(av)
                    } else if b == 1.0 {
                        av
                    } else {
                        one
                    }
                }
                BinaryOp::Mod => unreachable!("Mod takes the scalar path above"),
            };
            _mm256_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 8;
        }
        while i < n {
            out[i] = scalar_binary(op, a[i], b);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn binary_scalar_left(op: BinaryOp, a: f32, b: &[f32], out: &mut [f32]) {
    unsafe {
        let n = b.len();
        let va = _mm256_set1_ps(a);
        let mut i = 0usize;
        while i + 8 <= n {
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            let r = match op {
                BinaryOp::Add => _mm256_add_ps(va, bv),
                BinaryOp::Sub => _mm256_sub_ps(va, bv),
                BinaryOp::Mul => _mm256_mul_ps(va, bv),
                BinaryOp::Div => _mm256_div_ps(va, bv),
                _ => unreachable!("binary_scalar_left handles Add/Sub/Mul/Div"),
            };
            _mm256_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 8;
        }
        while i < n {
            out[i] = scalar_binary(op, a, b[i]);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn sum(a: &[f32]) -> f32 {
    unsafe {
        let n = a.len();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a.as_ptr().add(i)));
            acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(a.as_ptr().add(i + 8)));
            acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(a.as_ptr().add(i + 16)));
            acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(a.as_ptr().add(i + 24)));
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a.as_ptr().add(i)));
            i += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut out = hsum(acc);
        while i < n {
            out += a[i];
            i += 1;
        }
        out
    }
}
