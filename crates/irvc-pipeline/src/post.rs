//! Offline post-processing: reference `change_rms` and peak normalization.

/// Frame RMS with the librosa defaults used by the reference (`center=True`,
/// `pad_mode="constant"`, frame = `sr//2*2`, hop = `sr//2`).
pub fn rms_frames(x: &[f32], frame_length: usize, hop_length: usize) -> Vec<f32> {
    let pad = frame_length / 2;
    let total = x.len() + 2 * pad;
    if total < frame_length || hop_length == 0 {
        return Vec::new();
    }
    let n_frames = 1 + (total - frame_length) / hop_length;
    let mut out = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let start = f * hop_length;
        let mut acc = 0.0f64;
        for i in 0..frame_length {
            let p = start + i;
            if p >= pad && p < pad + x.len() {
                let v = x[p - pad] as f64;
                acc += v * v;
            }
        }
        out.push((acc / frame_length as f64).sqrt() as f32);
    }
    out
}

/// Linear interpolation matching `torch.nn.functional.interpolate(mode="linear", align_corners=False)`.
pub fn interp_linear_align_false(x: &[f32], out_len: usize) -> Vec<f32> {
    let in_len = x.len();
    if in_len == 0 || out_len == 0 {
        return vec![0.0; out_len];
    }
    if in_len == out_len {
        return x.to_vec();
    }
    let scale = in_len as f64 / out_len as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let q = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, in_len as f64 - 1.0);
        let i0 = q.floor() as usize;
        let i1 = (i0 + 1).min(in_len - 1);
        let frac = (q - i0 as f64) as f32;
        out.push(x[i0] * (1.0 - frac) + x[i1] * frac);
    }
    out
}

/// Reference `change_rms(data1, sr, data2, sr, rate)`.
pub fn change_rms(data1: &[f32], data2: &mut [f32], sr: u32, rate: f32) {
    if rate >= 1.0 || data2.is_empty() {
        return;
    }
    let frame_length = (sr as usize / 2) * 2;
    let hop_length = sr as usize / 2;
    let r1 = rms_frames(data1, frame_length, hop_length);
    let r2 = rms_frames(data2, frame_length, hop_length);
    if r1.is_empty() || r2.is_empty() {
        return;
    }
    let n = data2.len();
    let i1 = interp_linear_align_false(&r1, n);
    let i2 = interp_linear_align_false(&r2, n);
    for k in 0..n {
        let v1 = i1[k] as f64;
        let v2 = (i2[k] as f64).max(1e-6);
        let w = v1.powf((1.0 - rate) as f64) * v2.powf(rate as f64 - 1.0);
        data2[k] = (data2[k] as f64 * w) as f32;
    }
}

/// Peak normalization: divide by `max(|x|) / 0.99` when that factor exceeds 1.
pub fn peak_normalize(x: &mut [f32]) {
    let max_abs = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let audio_max = max_abs / 0.99;
    if audio_max > 1.0 {
        for v in x.iter_mut() {
            *v /= audio_max;
        }
    }
}
