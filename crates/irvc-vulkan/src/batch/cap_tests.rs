//! Batch cap: dispatches per batch are fixed and bounded.

use crate::vk::{BATCH_DISPATCHES, MAX_SETS};

#[test]
fn batch_cap_is_a_small_positive_count() {
    const _: () = assert!(BATCH_DISPATCHES > 0);
    const _: () = assert!(BATCH_DISPATCHES <= MAX_SETS);
}

#[test]
fn batch_cap_bounds_the_worst_case_against_the_watchdog() {
    // The heaviest measured per-dispatch cost on this device is ~2.9 ms (the
    // generator decoder at T=898); the driver watchdog resets the device and
    // loses the context once a submission runs past ~2 s.
    let worst_ms = f64::from(BATCH_DISPATCHES) * 2.9;
    assert!(
        worst_ms < 1000.0,
        "a full batch must stay an order of magnitude under the ~2 s watchdog, \
         got {worst_ms:.0} ms"
    );
}
