//! Audio comparison metrics (B1 golden gates).

/// Maximum absolute difference between two equal-length signals.
pub fn max_abs_diff(reference: &[f32], estimate: &[f32]) -> f32 {
    reference
        .iter()
        .zip(estimate)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

/// Signal-to-noise ratio in dB: 10*log10(sum(ref^2) / sum(err^2)).
pub fn snr_db(reference: &[f32], estimate: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (a, b) in reference.iter().zip(estimate) {
        let a = *a as f64;
        let b = *b as f64;
        sig += a * a;
        err += (a - b) * (a - b);
    }
    if err == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (sig / err).log10()
}

/// Pearson correlation coefficient.
pub fn pearson_r(reference: &[f32], estimate: &[f32]) -> f64 {
    let n = reference.len().min(estimate.len());
    if n == 0 {
        return 0.0;
    }
    let mut ma = 0.0f64;
    let mut mb = 0.0f64;
    for i in 0..n {
        ma += reference[i] as f64;
        mb += estimate[i] as f64;
    }
    ma /= n as f64;
    mb /= n as f64;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for i in 0..n {
        let da = reference[i] as f64 - ma;
        let db = estimate[i] as f64 - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va == 0.0 || vb == 0.0 {
        return 0.0;
    }
    cov / (va.sqrt() * vb.sqrt())
}
