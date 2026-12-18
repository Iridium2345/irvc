//! Batch cap and GRU dispatch GPU-time budget.

use crate::ops_net::{GRU_DISPATCH_WORK, gru_chunk_steps};
use crate::vk::{BATCH_DISPATCHES, MAX_SETS};

#[test]
fn batch_cap_is_a_small_positive_count() {
    const _: () = assert!(BATCH_DISPATCHES > 0);
    const _: () = assert!(BATCH_DISPATCHES <= MAX_SETS);
}

#[test]
fn gru_dispatch_budget_bounds_gpu_time() {
    // Measured on the target GPU (Radeon 890M, RADV): the GRU recurrence costs
    // ~0.53 ms per sequence step at hidden=256, input=384 (RMVPE seq=2272 took
    // 1.10-1.22 s in one dispatch, which overran the ~2 s device watchdog).
    let steps = gru_chunk_steps(256, 384, 2272);
    assert_eq!(steps, 136, "RMVPE shape must split into 136-step chunks");
    let ms = steps as f64 * 0.53;
    assert!(
        ms <= 100.0,
        "one GRU dispatch must stay under 100 ms of GPU time, got {ms:.1} ms"
    );
    assert_eq!(
        2272usize.div_ceil(steps),
        17,
        "RMVPE seq=2272 must split into 17 chunks"
    );
}

#[test]
fn gru_chunk_work_stays_within_the_budget() {
    for (h, input) in [(256usize, 384usize), (128, 256), (16, 16)] {
        let steps = gru_chunk_steps(h, input, 10_000);
        assert!(steps >= 1, "h={h} input={input}: chunk must be positive");
        let work = steps * 3 * h * (input + h);
        let step_work = 3 * h * (input + h);
        assert!(
            work <= GRU_DISPATCH_WORK.max(step_work),
            "h={h} input={input}: {steps} steps = {work} elements"
        );
    }
}
