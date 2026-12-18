//! Generic chunked parallel helper contract tests.

use std::sync::atomic::{AtomicUsize, Ordering};

use irvc_cpu::par::par_chunks;

#[test]
fn par_chunks_visits_every_index_once_with_its_slice() {
    let n = 1000usize;
    let mut out: Vec<usize> = vec![0; n];
    let seen = AtomicUsize::new(0);
    par_chunks(&mut out, |base, chunk| {
        for (k, slot) in chunk.iter_mut().enumerate() {
            *slot = base + k + 1;
            seen.fetch_add(1, Ordering::Relaxed);
        }
    });
    assert_eq!(seen.load(Ordering::Relaxed), n, "each index once");
    for (i, v) in out.iter().enumerate() {
        assert_eq!(*v, i + 1, "slot {i}");
    }
}

#[test]
fn par_chunks_handles_empty_and_tiny() {
    let mut empty: Vec<f32> = Vec::new();
    par_chunks(&mut empty, |_, _| panic!("must not run on empty input"));
    let mut tiny = [7u32; 1];
    par_chunks(&mut tiny, |base, chunk| {
        assert_eq!(base, 0);
        chunk[0] = 9;
    });
    assert_eq!(tiny[0], 9);
}

#[test]
fn par_chunks_matches_serial_on_larger_workload() {
    let n = 4096usize;
    let mut serial = vec![0u64; n];
    for (i, v) in serial.iter_mut().enumerate() {
        *v = (i as u64).wrapping_mul(6364136223846793005).rotate_left(7);
    }
    let mut parallel = vec![0u64; n];
    par_chunks(&mut parallel, |base, chunk| {
        for (k, slot) in chunk.iter_mut().enumerate() {
            let i = base + k;
            *slot = (i as u64).wrapping_mul(6364136223846793005).rotate_left(7);
        }
    });
    assert_eq!(serial, parallel);
}
