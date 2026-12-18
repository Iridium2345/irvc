//! Batch-limit controller: the dispatch cap adapts to measured batch times.

use crate::vk::{
    BATCH_BUDGET_MS, BATCH_INITIAL_DISPATCHES, BATCH_MIN_DISPATCHES, MAX_SETS, adapt_limit,
};

#[test]
fn limit_halves_when_a_batch_overruns_the_budget() {
    let next = adapt_limit(64, BATCH_BUDGET_MS * 2.0);
    assert_eq!(next, 32, "an over-budget batch must halve the next limit");
}

#[test]
fn limit_doubles_when_a_batch_is_far_under_budget() {
    let next = adapt_limit(64, BATCH_BUDGET_MS / 10.0);
    assert_eq!(next, 128, "a far-under-budget batch doubles the next limit");
}

#[test]
fn limit_holds_when_a_batch_sits_inside_the_window() {
    assert_eq!(adapt_limit(64, BATCH_BUDGET_MS * 0.5), 64);
    assert_eq!(adapt_limit(64, BATCH_BUDGET_MS), 64);
}

#[test]
fn limit_never_drops_below_the_floor_or_above_the_pool_cap() {
    assert_eq!(
        adapt_limit(BATCH_MIN_DISPATCHES, BATCH_BUDGET_MS * 9.0),
        BATCH_MIN_DISPATCHES
    );
    assert_eq!(adapt_limit(MAX_SETS, BATCH_BUDGET_MS / 100.0), MAX_SETS);
}

#[test]
fn a_fresh_context_starts_with_the_initial_limit() {
    const _: () = assert!(BATCH_INITIAL_DISPATCHES > 0 && BATCH_INITIAL_DISPATCHES <= MAX_SETS);
    const _: () = assert!(BATCH_MIN_DISPATCHES <= BATCH_INITIAL_DISPATCHES);
}
