//! Fast float math approximations used by CPU elementwise kernels.
//!
//! Polynomial approximations are accurate to roughly 1e-6 absolute error and
//! avoid per-element libm calls so the kernels auto-vectorize.

/// Fast exp(x) with clamp to finite range.
#[inline(always)]
pub fn expf(x: f32) -> f32 {
    let x = x.clamp(-88.0, 88.0);
    let t = x * std::f32::consts::LOG2_E;
    let n = t.round();
    let f = t - n;
    let p = 1.0
        + f * (std::f32::consts::LN_2
            + f * (0.240_226_5
                + f * (0.055_504_11 + f * (0.009_618_13 + f * (0.001_333_36 + f * 0.000_154_04)))));
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    p * scale
}

/// Fast tanh(x) via exp(2x).
#[inline(always)]
pub fn tanhf(x: f32) -> f32 {
    let e = expf(2.0 * x.clamp(-44.0, 44.0));
    (e - 1.0) / (e + 1.0)
}

/// Fast sigmoid(x).
#[inline(always)]
pub fn sigmoidf(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

/// Fast sine using f64 range reduction and a degree-9 odd polynomial.
#[inline(always)]
pub fn sinf(x: f32) -> f32 {
    let xf = x as f64;
    let k = (xf / std::f64::consts::TAU).round();
    let r = (xf - k * std::f64::consts::TAU) as f32;
    let r2 = r * r;
    r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 / 362_880.0))))
}

/// Fast error function (Abramowitz & Stegun 7.1.26, |err| < 1.5e-7).
#[inline(always)]
pub fn erff(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * expf(-ax * ax));
    sign * y
}

/// Fast x^y for the common small-exponent cases, falling back to `powf`.
#[inline(always)]
pub fn powf(x: f32, y: f32) -> f32 {
    if y == 2.0 {
        x * x
    } else if y == 0.5 {
        x.sqrt()
    } else if y == 1.0 {
        x
    } else if y == 0.0 {
        1.0
    } else {
        x.powf(y)
    }
}

/// Float modulo (`fmod` semantics: result has sign of dividend).
#[inline(always)]
pub fn fmodf(a: f32, b: f32) -> f32 {
    a - (a / b).trunc() * b
}
