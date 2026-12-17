//! AVX-512 kernels backing the runtime dispatch in `super`.

use irvc_backend::{BinaryOp, UnaryOp};

use super::avx512_math::{verf, vexp, vsigmoid, vtanh};
use super::{scalar_binary, scalar_unary};

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    unsafe {
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let av = _mm512_loadu_ps(a.as_ptr().add(i));
            let bv = _mm512_loadu_ps(b.as_ptr().add(i));
            acc = _mm512_fmadd_ps(av, bv, acc);
            i += 16;
        }
        let mut out = _mm512_reduce_add_ps(acc);
        while i < n {
            out += a[i] * b[i];
            i += 1;
        }
        out
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn gemv(a: &[f32], rows: usize, k: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = k;
    for r in 0..rows {
        let row = &a[r * k..r * k + n];
        // SAFETY: the caller guarantees `row`, `x` and `out` spans; tail
        // elements are handled scalar so no load crosses the row end.
        unsafe {
            let mut acc = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                let av = _mm512_loadu_ps(row.as_ptr().add(i));
                let xv = _mm512_loadu_ps(x.as_ptr().add(i));
                acc = _mm512_fmadd_ps(av, xv, acc);
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(acc);
            while i < n {
                sum += row[i] * x[i];
                i += 1;
            }
            out[r] = sum;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn axpy(y: &mut [f32], x: &[f32], a: f32) {
    use std::arch::x86_64::*;
    let n = y.len();
    unsafe {
        let va = _mm512_set1_ps(a);
        let mut i = 0usize;
        while i + 16 <= n {
            let yv = _mm512_loadu_ps(y.as_ptr().add(i));
            let xv = _mm512_loadu_ps(x.as_ptr().add(i));
            _mm512_storeu_ps(y.as_mut_ptr().add(i), _mm512_fmadd_ps(va, xv, yv));
            i += 16;
        }
        while i < n {
            y[i] += a * x[i];
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn binary(op: BinaryOp, a: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len();
    unsafe {
        let mut i = 0usize;
        while i + 16 <= n {
            let av = _mm512_loadu_ps(a.as_ptr().add(i));
            let bv = _mm512_loadu_ps(b.as_ptr().add(i));
            let r = match op {
                BinaryOp::Add => _mm512_add_ps(av, bv),
                BinaryOp::Sub => _mm512_sub_ps(av, bv),
                BinaryOp::Mul => _mm512_mul_ps(av, bv),
                BinaryOp::Div => _mm512_div_ps(av, bv),
                _ => unreachable!("binary_avx512 only handles Add/Sub/Mul/Div"),
            };
            _mm512_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 16;
        }
        while i < n {
            out[i] = scalar_binary(op, a[i], b[i]);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn unary(op: UnaryOp, a: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len();
    unsafe {
        let zero = _mm512_setzero_ps();
        let alpha = match op {
            UnaryOp::LeakyRelu(x) => _mm512_set1_ps(x),
            _ => _mm512_set1_ps(0.0),
        };
        if matches!(op, UnaryOp::Sin) {
            for i in 0..n {
                out[i] = scalar_unary(op, a[i]);
            }
            return;
        }
        let mut i = 0usize;
        while i + 16 <= n {
            let av = _mm512_loadu_ps(a.as_ptr().add(i));
            let r = match op {
                UnaryOp::Neg => _mm512_sub_ps(zero, av),
                UnaryOp::Relu => _mm512_max_ps(av, zero),
                UnaryOp::LeakyRelu(_) => {
                    let mask = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(av, zero);
                    _mm512_mask_blend_ps(mask, av, _mm512_mul_ps(av, alpha))
                }
                UnaryOp::Exp => vexp(av),
                UnaryOp::Sqrt => _mm512_sqrt_ps(av),
                UnaryOp::Erf => verf(av),
                UnaryOp::Tanh => vtanh(av),
                UnaryOp::Sigmoid => vsigmoid(av),
                UnaryOp::Sin => unreachable!("Sin returns before the vector loop"),
            };
            _mm512_storeu_ps(out.as_mut_ptr().add(i), r);
            i += 16;
        }
        while i < n {
            out[i] = scalar_unary(op, a[i]);
            i += 1;
        }
    }
}
