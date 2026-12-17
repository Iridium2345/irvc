//! AVX-512 kernels for scalar-operand binary ops and row sum.

use std::arch::x86_64::*;

use irvc_backend::BinaryOp;

use super::scalar_binary;

#[target_feature(enable = "avx512f")]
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
        let vb = _mm512_set1_ps(b);
        let one = _mm512_set1_ps(1.0);
        let mut i = 0usize;
        while i + 16 <= n {
            let av = _mm512_loadu_ps(a.as_ptr().add(i));
            let r = match op {
                BinaryOp::Add => _mm512_add_ps(av, vb),
                BinaryOp::Sub => _mm512_sub_ps(av, vb),
                BinaryOp::Mul => _mm512_mul_ps(av, vb),
                BinaryOp::Div => _mm512_div_ps(av, vb),
                BinaryOp::Pow => {
                    if b == 2.0 {
                        _mm512_mul_ps(av, av)
                    } else if b == 0.5 {
                        _mm512_sqrt_ps(av)
                    } else if b == 1.0 {
                        av
                    } else {
                        one
                    }
                }
                BinaryOp::Mod => unreachable!("Mod takes the scalar path above"),
            };
            _mm512_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 16;
        }
        while i < n {
            out[i] = scalar_binary(op, a[i], b);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn binary_scalar_left(op: BinaryOp, a: f32, b: &[f32], out: &mut [f32]) {
    unsafe {
        let n = b.len();
        let va = _mm512_set1_ps(a);
        let mut i = 0usize;
        while i + 16 <= n {
            let bv = _mm512_loadu_ps(b.as_ptr().add(i));
            let r = match op {
                BinaryOp::Add => _mm512_add_ps(va, bv),
                BinaryOp::Sub => _mm512_sub_ps(va, bv),
                BinaryOp::Mul => _mm512_mul_ps(va, bv),
                BinaryOp::Div => _mm512_div_ps(va, bv),
                _ => unreachable!("binary_scalar_left handles Add/Sub/Mul/Div"),
            };
            _mm512_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 16;
        }
        while i < n {
            out[i] = scalar_binary(op, a, b[i]);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn sum(a: &[f32]) -> f32 {
    unsafe {
        let n = a.len();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 64 <= n {
            acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(a.as_ptr().add(i)));
            acc1 = _mm512_add_ps(acc1, _mm512_loadu_ps(a.as_ptr().add(i + 16)));
            acc2 = _mm512_add_ps(acc2, _mm512_loadu_ps(a.as_ptr().add(i + 32)));
            acc3 = _mm512_add_ps(acc3, _mm512_loadu_ps(a.as_ptr().add(i + 48)));
            i += 64;
        }
        while i + 16 <= n {
            acc0 = _mm512_add_ps(acc0, _mm512_loadu_ps(a.as_ptr().add(i)));
            i += 16;
        }
        let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        let mut out = _mm512_reduce_add_ps(acc);
        while i < n {
            out += a[i];
            i += 1;
        }
        out
    }
}
