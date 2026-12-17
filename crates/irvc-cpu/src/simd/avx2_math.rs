//! AVX2 vector transcendental approximations mirroring `crate::math`.
//!
//! AVX2 does not imply FMA, so every step keeps separate mul/add and matches
//! the scalar approximation bit-for-bit.

use std::arch::x86_64::*;

const ROUND_ZERO: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;

/// Clamp that preserves NaN (`min`/`max` would replace NaN with an operand).
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn clamp_nan(v: __m256, lo: f32, hi: f32) -> __m256 {
    let lo_v = _mm256_set1_ps(lo);
    let hi_v = _mm256_set1_ps(hi);
    let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(v, lo_v);
    let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(v, hi_v);
    let out = _mm256_blendv_ps(v, lo_v, lt);
    _mm256_blendv_ps(out, hi_v, gt)
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vexp(x: __m256) -> __m256 {
    unsafe {
        let x = clamp_nan(x, -88.0, 88.0);
        let t = _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E));
        let sign = _mm256_and_si256(_mm256_castps_si256(t), _mm256_set1_epi32(i32::MIN));
        let half = _mm256_castsi256_ps(_mm256_or_si256(sign, _mm256_set1_epi32(0x3f00_0000)));
        let n = _mm256_round_ps::<ROUND_ZERO>(_mm256_add_ps(t, half));
        let f = _mm256_sub_ps(t, n);
        let mut p = _mm256_set1_ps(0.000_154_04);
        p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(0.001_333_36));
        p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(0.009_618_13));
        p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(0.055_504_11));
        p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(0.240_226_5));
        p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(std::f32::consts::LN_2));
        p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(1.0));
        let ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ni));
        _mm256_mul_ps(p, scale)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn verf(v: __m256) -> __m256 {
    unsafe {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let neg = _mm256_cmp_ps::<_CMP_LT_OQ>(v, zero);
        let sign = _mm256_blendv_ps(one, _mm256_set1_ps(-1.0), neg);
        let ax = _mm256_castsi256_ps(_mm256_and_si256(
            _mm256_castps_si256(v),
            _mm256_set1_epi32(0x7fff_ffff),
        ));
        let t = _mm256_div_ps(
            one,
            _mm256_add_ps(one, _mm256_mul_ps(_mm256_set1_ps(0.327_591_1), ax)),
        );
        let mut p = _mm256_set1_ps(1.061_405_4);
        p = _mm256_sub_ps(_mm256_mul_ps(p, t), _mm256_set1_ps(1.453_152_1));
        p = _mm256_add_ps(_mm256_mul_ps(p, t), _mm256_set1_ps(1.421_413_8));
        p = _mm256_sub_ps(_mm256_mul_ps(p, t), _mm256_set1_ps(0.284_496_72));
        p = _mm256_add_ps(_mm256_mul_ps(p, t), _mm256_set1_ps(0.254_829_6));
        let sq = _mm256_mul_ps(ax, ax);
        let e = vexp(_mm256_sub_ps(zero, sq));
        let y = _mm256_sub_ps(one, _mm256_mul_ps(_mm256_mul_ps(p, t), e));
        _mm256_mul_ps(sign, y)
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vtanh(v: __m256) -> __m256 {
    unsafe {
        let x = clamp_nan(v, -44.0, 44.0);
        let one = _mm256_set1_ps(1.0);
        let e = vexp(_mm256_mul_ps(_mm256_set1_ps(2.0), x));
        _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one))
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vsigmoid(v: __m256) -> __m256 {
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let e = vexp(_mm256_sub_ps(_mm256_setzero_ps(), v));
        _mm256_div_ps(one, _mm256_add_ps(one, e))
    }
}
