//! Synthetic input feeds for the `irvc-v2 bench` stages.

use std::collections::HashMap;

use irvc_core::{Result, Tensor};

pub(super) fn contentvec(window: usize) -> Result<HashMap<String, Tensor>> {
    let mut feeds = HashMap::new();
    let cv_in: Vec<f32> = (0..window)
        .map(|k| ((k as f32) * 0.001).sin() * 0.1)
        .collect();
    feeds.insert(
        "source".to_string(),
        Tensor::new_f32(vec![1, 1, window], cv_in)?,
    );
    Ok(feeds)
}

pub(super) fn rmvpe(r_frames: usize) -> Result<HashMap<String, Tensor>> {
    let mut feeds = HashMap::new();
    let r_in: Vec<f32> = (0..128 * r_frames)
        .map(|k| ((k as f32) * 0.003).sin() * 0.1)
        .collect();
    feeds.insert(
        "input".to_string(),
        Tensor::new_f32(vec![1, 128, r_frames], r_in)?,
    );
    Ok(feeds)
}

pub(super) fn generator(frames: usize) -> Result<HashMap<String, Tensor>> {
    let mut feeds = HashMap::new();
    let phone: Vec<f32> = (0..frames * 768)
        .map(|k| ((k as f32) * 0.001).sin() * 0.1)
        .collect();
    let rnd: Vec<f32> = (0..192 * frames)
        .map(|k| ((k as f32) * 0.002).cos() * 0.1)
        .collect();
    feeds.insert(
        "phone".to_string(),
        Tensor::new_f32(vec![1, frames, 768], phone)?,
    );
    feeds.insert(
        "phone_lengths".to_string(),
        Tensor::new_i64(vec![1], vec![frames as i64])?,
    );
    feeds.insert(
        "pitch".to_string(),
        Tensor::new_i64(vec![1, frames], vec![3; frames])?,
    );
    feeds.insert(
        "pitchf".to_string(),
        Tensor::new_f32(vec![1, frames], vec![200.0; frames])?,
    );
    feeds.insert("ds".to_string(), Tensor::new_i64(vec![1], vec![0])?);
    feeds.insert(
        "rnd".to_string(),
        Tensor::new_f32(vec![1, 192, frames], rnd)?,
    );
    Ok(feeds)
}
