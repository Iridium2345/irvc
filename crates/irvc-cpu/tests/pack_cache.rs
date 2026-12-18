//! ConvTranspose packed-weight cache contract tests.

mod common;

use common::lcg;
use irvc_backend::ConvTransposeAttr;
use irvc_core::Tensor;
use irvc_cpu::conv::conv_transpose;
use irvc_cpu::conv::pack_cache;

/// The packed-weight cache is process-global; serialise the tests that reset it.
static CACHE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn attrs_1d() -> ConvTransposeAttr {
    ConvTransposeAttr {
        kernel_shape: vec![3],
        strides: vec![1],
        pads: vec![1, 1],
        dilations: vec![1],
        group: 1,
        output_padding: vec![0],
    }
}

fn run_1d(x: &Tensor, w: &Tensor, b: &Tensor) -> Vec<f32> {
    conv_transpose(x, w, Some(b), &attrs_1d())
        .expect("deconv1d")
        .as_f32()
        .expect("f32")
        .to_vec()
}

#[test]
fn packed_weights_bitwise_stable_and_reused() {
    let _g = lock();
    let mut seed = 7u64;
    let x = Tensor::new_f32(vec![1, 6, 9], lcg(&mut seed, 6 * 9)).expect("x");
    let w = Tensor::new_f32(vec![6, 6, 3], lcg(&mut seed, 6 * 6 * 3)).expect("w");
    let b = Tensor::new_f32(vec![6], lcg(&mut seed, 6)).expect("b");
    pack_cache::clear();
    let first = run_1d(&x, &w, &b);
    let s1 = pack_cache::stats();
    assert_eq!(s1.builds, 1, "first call packs once");
    let second = run_1d(&x, &w, &b);
    let s2 = pack_cache::stats();
    assert_eq!(s2.builds, 1, "same weight tensor must reuse the pack");
    assert!(s2.hits >= 1, "second call must hit the cache");
    assert_eq!(
        first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        second.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "cached pack must be bitwise identical"
    );
}

#[test]
fn changed_weight_rebuilds() {
    let _g = lock();
    let mut seed = 11u64;
    let x = Tensor::new_f32(vec![1, 4, 7], lcg(&mut seed, 4 * 7)).expect("x");
    let mut w = Tensor::new_f32(vec![4, 4, 3], lcg(&mut seed, 4 * 4 * 3)).expect("w");
    let b = Tensor::new_f32(vec![4], lcg(&mut seed, 4)).expect("b");
    pack_cache::clear();
    let before = run_1d(&x, &w, &b);
    // Mutate the weight data in place (same allocation, same length).
    {
        let s = w.as_f32_mut().expect("mut");
        for (i, v) in s.iter_mut().enumerate() {
            *v = *v * 0.5 + 0.01 * (i % 5) as f32;
        }
    }
    let after = run_1d(&x, &w, &b);
    let stats = pack_cache::stats();
    assert_eq!(stats.builds, 2, "changed content must repack");
    assert_ne!(
        before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "output must reflect the new weight values"
    );
    // The cached path must equal a fresh unpacked computation.
    pack_cache::clear();
    let fresh = run_1d(&x, &w, &b);
    assert_eq!(
        after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        fresh.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "cached result must equal a fresh pack"
    );
}

#[test]
fn deconv2d_pack_is_cached_too() {
    let _g = lock();
    let mut seed = 23u64;
    let x = Tensor::new_f32(vec![1, 3, 8, 8], lcg(&mut seed, 3 * 64)).expect("x");
    let w = Tensor::new_f32(vec![3, 4, 3, 3], lcg(&mut seed, 3 * 4 * 9)).expect("w");
    let b = Tensor::new_f32(vec![4], lcg(&mut seed, 4)).expect("b");
    let a = ConvTransposeAttr {
        kernel_shape: vec![3, 3],
        strides: vec![2, 2],
        pads: vec![1, 1, 1, 1],
        dilations: vec![1, 1],
        group: 1,
        output_padding: vec![0, 0],
    };
    pack_cache::clear();
    let out1 = conv_transpose(&x, &w, Some(&b), &a)
        .expect("deconv2d")
        .as_f32()
        .expect("f32")
        .to_vec();
    let s1 = pack_cache::stats();
    let out2 = conv_transpose(&x, &w, Some(&b), &a)
        .expect("deconv2d")
        .as_f32()
        .expect("f32")
        .to_vec();
    let s2 = pack_cache::stats();
    assert_eq!(s1.builds, s2.builds, "second 2d call must not repack");
    assert_eq!(
        out1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}
