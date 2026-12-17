//! Runtime-dispatched SIMD kernels: AVX-512, AVX2, then scalar.

use irvc_backend::{BinaryOp, UnaryOp};

use crate::math;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx2_math;
#[cfg(target_arch = "x86_64")]
mod avx2_ops;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod avx512_math;
#[cfg(target_arch = "x86_64")]
mod avx512_ops;
#[cfg(all(test, target_arch = "x86_64"))]
mod elem_tests;
#[cfg(all(test, target_arch = "x86_64"))]
mod tests;

/// Dot product of two equal-length slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; slices are in bounds.
            return unsafe { avx512::dot(&a[..n], &b[..n]) };
        }
        if n >= 8 && is_x86_feature_detected!("avx2") {
            // SAFETY: feature checked above; slices are in bounds.
            return unsafe { avx2::dot(&a[..n], &b[..n]) };
        }
    }
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

/// Row-major `rows x k` matrix times vector `x`; `out[r] = a[r, :] . x`.
///
/// Requires `a.len() >= rows * k`, `x.len() >= k` and `out.len() >= rows`.
pub(crate) fn gemv(a: &[f32], rows: usize, k: usize, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if k >= 16 && is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; slice spans are checked below.
            unsafe { avx512::gemv(a, rows, k, x, out) };
            return;
        }
        if k >= 8 && is_x86_feature_detected!("avx2") {
            // SAFETY: feature checked above; slice spans are checked below.
            unsafe { avx2::gemv(a, rows, k, x, out) };
            return;
        }
    }
    for r in 0..rows {
        out[r] = dot(&a[r * k..r * k + k], &x[..k]);
    }
}

/// `y += a * x` over the common length of both slices.
pub fn axpy(y: &mut [f32], x: &[f32], a: f32) {
    let n = y.len().min(x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; slices are in bounds.
            unsafe { avx512::axpy(&mut y[..n], &x[..n], a) };
            return;
        }
        if n >= 8 && is_x86_feature_detected!("avx2") {
            // SAFETY: feature checked above; slices are in bounds.
            unsafe { avx2::axpy(&mut y[..n], &x[..n], a) };
            return;
        }
    }
    for i in 0..n {
        y[i] += a * x[i];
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
        if fast {
            if n >= 16 && is_x86_feature_detected!("avx512f") {
                // SAFETY: feature checked above; slices are in bounds.
                unsafe { avx512::binary(op, &a[..n], &b[..n], &mut out[..n]) };
                return;
            }
            if n >= 8 && is_x86_feature_detected!("avx2") {
                // SAFETY: feature checked above; slices are in bounds.
                unsafe { avx2::binary(op, &a[..n], &b[..n], &mut out[..n]) };
                return;
            }
        }
    }
    for i in 0..n {
        out[i] = scalar_binary(op, a[i], b[i]);
    }
}

/// `out = op(a, b)` where `b` is scalar.
pub fn binary_scalar(op: BinaryOp, a: &[f32], b: f32, out: &mut [f32]) {
    let n = out.len().min(a.len());
    #[cfg(target_arch = "x86_64")]
    {
        if scalar_rhs_fast(op, b) {
            if n >= 16 && is_x86_feature_detected!("avx512f") {
                // SAFETY: feature checked above; slices are in bounds.
                unsafe { avx512_ops::binary_scalar(op, &a[..n], b, &mut out[..n]) };
                return;
            }
            if n >= 8 && is_x86_feature_detected!("avx2") {
                // SAFETY: feature checked above; slices are in bounds.
                unsafe { avx2_ops::binary_scalar(op, &a[..n], b, &mut out[..n]) };
                return;
            }
        }
    }
    for i in 0..n {
        out[i] = scalar_binary(op, a[i], b);
    }
}

/// `out = op(a, b)` where `a` is scalar.
pub fn binary_scalar_left(op: BinaryOp, a: f32, b: &[f32], out: &mut [f32]) {
    let n = out.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
        ) {
            if n >= 16 && is_x86_feature_detected!("avx512f") {
                // SAFETY: feature checked above; slices are in bounds.
                unsafe { avx512_ops::binary_scalar_left(op, a, &b[..n], &mut out[..n]) };
                return;
            }
            if n >= 8 && is_x86_feature_detected!("avx2") {
                // SAFETY: feature checked above; slices are in bounds.
                unsafe { avx2_ops::binary_scalar_left(op, a, &b[..n], &mut out[..n]) };
                return;
            }
        }
    }
    for i in 0..n {
        out[i] = scalar_binary(op, a, b[i]);
    }
}

/// Operations a SIMD tier reproduces bit-exactly for a scalar right operand.
fn scalar_rhs_fast(op: BinaryOp, b: f32) -> bool {
    match op {
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => true,
        BinaryOp::Pow => matches!(b, 0.0 | 0.5 | 1.0 | 2.0),
        BinaryOp::Mod => false,
    }
}

/// Sum of all elements.
pub fn sum(a: &[f32]) -> f32 {
    let n = a.len();
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; slice is in bounds.
            return unsafe { avx512_ops::sum(&a[..n]) };
        }
        if n >= 8 && is_x86_feature_detected!("avx2") {
            // SAFETY: feature checked above; slice is in bounds.
            return unsafe { avx2_ops::sum(&a[..n]) };
        }
    }
    let mut acc = 0.0f32;
    for &v in a {
        acc += v;
    }
    acc
}

#[inline]
pub(crate) fn scalar_binary(op: BinaryOp, x: f32, y: f32) -> f32 {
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
        let fast = !matches!(op, UnaryOp::Sin);
        if fast {
            if n >= 16 && is_x86_feature_detected!("avx512f") {
                // SAFETY: feature checked above; slices are in bounds.
                unsafe { avx512::unary(op, &a[..n], &mut out[..n]) };
                return;
            }
            if n >= 8 && is_x86_feature_detected!("avx2") {
                // SAFETY: feature checked above; slices are in bounds.
                unsafe { avx2::unary(op, &a[..n], &mut out[..n]) };
                return;
            }
        }
    }
    for i in 0..n {
        out[i] = scalar_unary(op, a[i]);
    }
}
