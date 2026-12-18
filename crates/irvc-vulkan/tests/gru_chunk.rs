//! GRU chunking: numerical parity across chunk boundaries and one batch per chunk.

use irvc_backend::{Backend, GruAttr};
use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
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

fn vk() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            None
        }
    }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Shape and attributes of one GRU case.
struct Case {
    seq: usize,
    batch: usize,
    input: usize,
    h: usize,
    direction: &'static str,
    lbr: bool,
}

impl Case {
    fn label(&self) -> String {
        format!(
            "{} seq={} batch={} input={} h={} lbr={}",
            self.direction, self.seq, self.batch, self.input, self.h, self.lbr
        )
    }
}

fn scale(mut v: Vec<f32>, k: f32) -> Vec<f32> {
    for x in &mut v {
        *x *= k;
    }
    v
}

fn tensors(c: &Case, seed: u64) -> (Tensor, Tensor, Tensor, Tensor) {
    let dirs = if c.direction == "bidirectional" { 2 } else { 1 };
    let x = Tensor::new_f32(
        vec![c.seq, c.batch, c.input],
        scale(rng_f32(c.seq * c.batch * c.input, seed), 0.5),
    )
    .unwrap();
    let w = Tensor::new_f32(
        vec![dirs, 3 * c.h, c.input],
        scale(rng_f32(dirs * 3 * c.h * c.input, seed + 1), 0.05),
    )
    .unwrap();
    let r = Tensor::new_f32(
        vec![dirs, 3 * c.h, c.h],
        scale(rng_f32(dirs * 3 * c.h * c.h, seed + 2), 0.05),
    )
    .unwrap();
    let b = Tensor::new_f32(
        vec![dirs, 6 * c.h],
        scale(rng_f32(dirs * 6 * c.h, seed + 3), 0.05),
    )
    .unwrap();
    (x, w, r, b)
}

/// Run one case on CPU and Vulkan, check parity and return the device
/// dispatch/batch deltas of the GRU call.
fn run_case(cpu: &CpuBackend, vk: &VulkanBackend, c: &Case, seed: u64) -> (u64, u64) {
    let (x, w, r, b) = tensors(c, seed);
    let attr = GruAttr {
        hidden_size: c.h,
        direction: c.direction.to_string(),
        linear_before_reset: c.lbr,
        layout: 0,
    };
    let before = vk.stats().unwrap();
    let rv = vk.gru(&x, &w, &r, &b, &attr).unwrap();
    let after = vk.stats().unwrap();
    let rc = cpu.gru(&x, &w, &r, &b, &attr).unwrap();
    assert_eq!(rc.y.shape, rv.y.shape, "{}: y shape", c.label());
    assert_eq!(rc.y_h.shape, rv.y_h.shape, "{}: y_h shape", c.label());
    let dy = max_diff(rc.y.as_f32().unwrap(), rv.y.as_f32().unwrap());
    let dh = max_diff(rc.y_h.as_f32().unwrap(), rv.y_h.as_f32().unwrap());
    assert!(dy <= 2e-4, "{}: y max_abs_diff {dy}", c.label());
    assert!(dh <= 2e-4, "{}: y_h max_abs_diff {dh}", c.label());
    (
        after.dispatches - before.dispatches,
        after.batches - before.batches,
    )
}

#[test]
fn gru_single_chunk_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    let cases = [
        Case {
            seq: 5,
            batch: 1,
            input: 32,
            h: 16,
            direction: "forward",
            lbr: true,
        },
        Case {
            seq: 7,
            batch: 1,
            input: 24,
            h: 32,
            direction: "bidirectional",
            lbr: false,
        },
        Case {
            seq: 6,
            batch: 2,
            input: 16,
            h: 16,
            direction: "forward",
            lbr: true,
        },
        Case {
            seq: 6,
            batch: 1,
            input: 16,
            h: 16,
            direction: "reverse",
            lbr: true,
        },
    ];
    for (i, c) in cases.iter().enumerate() {
        let (dispatches, batches) = run_case(&cpu, &vk, c, 100 + i as u64);
        assert_eq!(dispatches, 1, "{}: one dispatch", c.label());
        assert_eq!(batches, 1, "{}: one batch", c.label());
    }
}

#[test]
fn gru_multi_chunk_carries_hidden_state() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    // hidden=256, input=384 gives 136 steps per chunk, so seq=300 spans 3
    // chunks and seq=137 splits with a single-step tail chunk.
    let cases = [
        (300usize, 1usize, 3u64, "bidirectional", true),
        (137, 1, 2, "bidirectional", true),
        (137, 2, 2, "forward", true),
        (137, 2, 2, "forward", false),
        (137, 1, 2, "reverse", false),
    ];
    for (i, (seq, batch, chunks, direction, lbr)) in cases.iter().enumerate() {
        let c = Case {
            seq: *seq,
            batch: *batch,
            input: 384,
            h: 256,
            direction,
            lbr: *lbr,
        };
        let (dispatches, batches) = run_case(&cpu, &vk, &c, 200 + i as u64);
        assert_eq!(dispatches, *chunks, "{}: dispatch count", c.label());
        assert_eq!(batches, *chunks, "{}: one batch per chunk", c.label());
    }
}
