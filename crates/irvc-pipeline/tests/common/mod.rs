//! Shared golden/parity helpers for pipeline stage and full-chain tests.

use std::collections::HashMap;

use irvc_core::{Result, Tensor};
use irvc_pipeline::{fixtures_dir, npy, require};

pub fn golden(name: &str) -> Option<Tensor> {
    let p = fixtures_dir().join(name);
    require(&p).map(|p| npy::load_npy(&p).expect("load npy"))
}

pub fn protect_feats(feats: &[f32], pitchf: &[f32], protect: f32) -> Vec<f32> {
    let t = pitchf.len();
    let mut out = feats.to_vec();
    for i in 0..t {
        let m = if pitchf[i] > 0.0 { 1.0 } else { protect };
        for d in 0..768 {
            out[i * 768 + d] *= m;
        }
    }
    out
}

pub fn generator_feeds(
    t_len: usize,
    phone: Vec<f32>,
    pitch: &Tensor,
    pitchf: &[f32],
    rnd: &Tensor,
) -> Result<HashMap<String, Tensor>> {
    let mut feeds = HashMap::new();
    feeds.insert(
        "phone".to_string(),
        Tensor::new_f32(vec![1, t_len, 768], phone)?,
    );
    feeds.insert(
        "phone_lengths".to_string(),
        Tensor::new_i64(vec![1], vec![t_len as i64])?,
    );
    feeds.insert(
        "pitch".to_string(),
        Tensor::new_i64(vec![1, t_len], pitch.as_i64()?.to_vec())?,
    );
    feeds.insert(
        "pitchf".to_string(),
        Tensor::new_f32(vec![1, t_len], pitchf.to_vec())?,
    );
    feeds.insert("ds".to_string(), Tensor::new_i64(vec![1], vec![0])?);
    feeds.insert(
        "rnd".to_string(),
        Tensor::new_f32(vec![1, 192, t_len], rnd.as_f32()?.to_vec())?,
    );
    Ok(feeds)
}
