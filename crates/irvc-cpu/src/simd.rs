//! Runtime-dispatched SIMD kernels (AVX-512 with portable fallback).

use irvc_backend::{BinaryOp, UnaryOp};

use crate::math;

/// Dot product of two equal-length slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; slices are in bounds.
            return unsafe { dot_avx512(&a[..n], &b[..n]) };
        }
    }
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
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

/// `y += a * x` over the common length of both slices.
pub fn axpy(y: &mut [f32], x: &[f32], a: f32) {
    let n = y.len().min(x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; slices are in bounds.
            unsafe { axpy_avx512(&mut y[..n], &x[..n], a) };
            return;
        }
    }
    for i in 0..n {
        y[i] += a * x[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_avx512(y: &mut [f32], x: &[f32], a: f32) {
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

/// `out = a op b` for equal-length slices.
pub fn binary_apply(op: BinaryOp, a: &[f32], b: &[f32], out: &mut [f32]) {
    let n = out.len().min(a.len()).min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        let fast = matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
        );
        if fast && n >= 16 && is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; slices are in bounds.
            unsafe { binary_avx512(op, &a[..n], &b[..n], &mut out[..n]) };
            return;
        }
    }
    for i in 0..n {
        out[i] = scalar_binary(op, a[i], b[i]);
    }
}

/// `out = a op b` where `b` is scalar.
pub fn binary_scalar(op: BinaryOp, a: &[f32], b: f32, out: &mut [f32]) {
    let n = out.len().min(a.len());
    for i in 0..n {
        out[i] = scalar_binary(op, a[i], b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn binary_avx512(op: BinaryOp, a: &[f32], b: &[f32], out: &mut [f32]) {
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

#[inline]
fn scalar_binary(op: BinaryOp, x: f32, y: f32) -> f32 {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        BinaryOp::Pow => math::powf(x, y),
        BinaryOp::Mod => math::fmodf(x, y),
    }
}

#[inline]
pub fn scalar_unary(op: UnaryOp, v: f32) -> f32 {
    match op {
        UnaryOp::Neg => -v,
        UnaryOp::Exp => math::expf(v),
        UnaryOp::Sqrt => v.sqrt(),
        UnaryOp::Erf => math::erff(v),
        UnaryOp::Tanh => math::tanhf(v),
        UnaryOp::Sigmoid => math::sigmoidf(v),
        UnaryOp::Relu => v.max(0.0),
        UnaryOp::LeakyRelu(a) => {
            if v >= 0.0 {
                v
            } else {
                a * v
            }
        }
        UnaryOp::Sin => math::sinf(v),
    }
}

/// `out = op(a)` for equal-length slices.
pub fn unary_apply(op: UnaryOp, a: &[f32], out: &mut [f32]) {
    let n = out.len().min(a.len());
    #[cfg(target_arch = "x86_64")]
    {
        let fast = matches!(op, UnaryOp::Neg | UnaryOp::Relu | UnaryOp::LeakyRelu(_));
        if fast && n >= 16 && is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; slices are in bounds.
            unsafe { unary_avx512(op, &a[..n], &mut out[..n]) };
            return;
        }
    }
    for i in 0..n {
        out[i] = scalar_unary(op, a[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn unary_avx512(op: UnaryOp, a: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len();
    unsafe {
        let zero = _mm512_setzero_ps();
        let alpha = match op {
            UnaryOp::LeakyRelu(x) => _mm512_set1_ps(x),
            _ => _mm512_set1_ps(0.0),
        };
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
                _ => unreachable!("unary_avx512 only handles Neg/Relu/LeakyRelu"),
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
