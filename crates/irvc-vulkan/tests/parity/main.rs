//! Op-level parity: Vulkan backend vs CPU backend on identical inputs.
//!
//! Exercises the tiled conv/convtranspose/gemm shaders and the device-resident
//! execution path (device tensors uploaded once per op chain).

mod conv;
mod elem;
mod gemm;

use irvc_core::Tensor;
use irvc_vulkan::VulkanBackend;

fn rng_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn check(label: &str, cpu: &Tensor, vk: &Tensor, tol: f32) {
    assert_eq!(cpu.shape, vk.shape, "{label}: shape mismatch");
    let d = max_diff(cpu.as_f32().unwrap(), vk.as_f32().unwrap());
    assert!(d <= tol, "{label}: max_abs_diff {d} > {tol}");
}

/// Skip guard: returns `None` when no Vulkan device is usable.
fn vk() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            None
        }
    }
}
