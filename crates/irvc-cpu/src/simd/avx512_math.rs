//! AVX-512 vector transcendental approximations mirroring `crate::math`.
//!
//! Each helper evaluates the same polynomial in the same operation order as
//! the scalar approximation (separate mul/add, no FMA) so both tiers agree.

use std::arch::x86_64::*;

const ROUND_ZERO: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;

/// Clamp that preserves NaN (`min`/`max` would replace NaN with an operand).
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn clamp_nan(v: __m512, lo: f32, hi: f32) -> __m512 {
    let lo_v = _mm512_set1_ps(lo);
    let hi_v = _mm512_set1_ps(hi);
    let lt = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, lo_v);
    let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, hi_v);
    let out = _mm512_mask_mov_ps(v, lt, lo_v);
    _mm512_mask_mov_ps(out, gt, hi_v)
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn vexp(x: __m512) -> __m512 {
    unsafe {
        let x = clamp_nan(x, -88.0, 88.0);
        let t = _mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E));
        let sign = _mm512_and_epi32(_mm512_castps_si512(t), _mm512_set1_epi32(i32::MIN));
        let half = _mm512_castsi512_ps(_mm512_or_epi32(sign, _mm512_set1_epi32(0x3f00_0000)));
        let n = _mm512_roundscale_ps::<ROUND_ZERO>(_mm512_add_ps(t, half));
        let f = _mm512_sub_ps(t, n);
        let mut p = _mm512_set1_ps(0.000_154_04);
        p = _mm512_add_ps(_mm512_mul_ps(p, f), _mm512_set1_ps(0.001_333_36));
        p = _mm512_add_ps(_mm512_mul_ps(p, f), _mm512_set1_ps(0.009_618_13));
        p = _mm512_add_ps(_mm512_mul_ps(p, f), _mm512_set1_ps(0.055_504_11));
        p = _mm512_add_ps(_mm512_mul_ps(p, f), _mm512_set1_ps(0.240_226_5));
        p = _mm512_add_ps(_mm512_mul_ps(p, f), _mm512_set1_ps(std::f32::consts::LN_2));
        p = _mm512_add_ps(_mm512_mul_ps(p, f), _mm512_set1_ps(1.0));
        let ni = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));
        let scale = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(ni));
        _mm512_mul_ps(p, scale)
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn verf(v: __m512) -> __m512 {
    unsafe {
        let zero = _mm512_setzero_ps();
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, zero);
        let sign = _mm512_mask_blend_ps(neg, one, _mm512_set1_ps(-1.0));
        let ax = _mm512_castsi512_ps(_mm512_and_epi32(
            _mm512_castps_si512(v),
            _mm512_set1_epi32(0x7fff_ffff),
        ));
        let t = _mm512_div_ps(
            one,
            _mm512_add_ps(one, _mm512_mul_ps(_mm512_set1_ps(0.327_591_1), ax)),
        );
        let mut p = _mm512_set1_ps(1.061_405_4);
        p = _mm512_sub_ps(_mm512_mul_ps(p, t), _mm512_set1_ps(1.453_152_1));
        p = _mm512_add_ps(_mm512_mul_ps(p, t), _mm512_set1_ps(1.421_413_8));
        p = _mm512_sub_ps(_mm512_mul_ps(p, t), _mm512_set1_ps(0.284_496_72));
        p = _mm512_add_ps(_mm512_mul_ps(p, t), _mm512_set1_ps(0.254_829_6));
        let sq = _mm512_mul_ps(ax, ax);
        let e = vexp(_mm512_sub_ps(zero, sq));
        let y = _mm512_sub_ps(one, _mm512_mul_ps(_mm512_mul_ps(p, t), e));
        _mm512_mul_ps(sign, y)
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn vtanh(v: __m512) -> __m512 {
    unsafe {
        let x = clamp_nan(v, -44.0, 44.0);
        let one = _mm512_set1_ps(1.0);
        let e = vexp(_mm512_mul_ps(_mm512_set1_ps(2.0), x));
        _mm512_div_ps(_mm512_sub_ps(e, one), _mm512_add_ps(e, one))
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn vsigmoid(v: __m512) -> __m512 {
    unsafe {
        let one = _mm512_set1_ps(1.0);
        let e = vexp(_mm512_sub_ps(_mm512_setzero_ps(), v));
        _mm512_div_ps(one, _mm512_add_ps(one, e))
    }
}
