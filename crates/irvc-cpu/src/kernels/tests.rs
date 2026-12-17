//! Parity tests: AVX-512 and AVX2 micro-tiles must match the scalar tier.

use super::{Tier, TileJob, avx2, avx512, scalar, tier};

fn lcg(seed: &mut u64, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((*seed >> 33) as u32 as f32) / (u32::MAX as f32);
        out.push(unit * 2.0 - 1.0);
    }
    out
}

/// Compare one tier against the scalar reference on the same job.
fn compare_tier(
    name: &str,
    job: &TileJob<'_>,
    ldc: usize,
    beta: f32,
    f: unsafe fn(&TileJob<'_>, &mut [f32], usize, f32),
) {
    let rows = job.mr;
    let mut want = vec![0.0f32; rows * ldc];
    let mut got = vec![0.0f32; rows * ldc];
    for (i, v) in want.iter_mut().enumerate() {
        *v = ((i % 7) as f32) * 0.25 - 0.5;
    }
    got.copy_from_slice(&want);
    scalar::tile(job, &mut want, ldc, beta);
    // SAFETY: callers pass a tier function only after checking its CPU feature.
    unsafe { f(job, &mut got, ldc, beta) };
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-4 * (1.0 + w.abs());
        assert!(
            (g - w).abs() <= tol,
            "{name}[{i}]: got {g}, scalar {w}, tol {tol}"
        );
    }
}

struct Case {
    mr: usize,
    nr: usize,
    groups: usize,
    taps: usize,
    a_row: usize,
    a_g: usize,
    a_k: usize,
    b_g: usize,
    b_row: usize,
    b_col: usize,
}

fn run_case(c: &Case, beta: f32) {
    let mut seed = 0x1234_5678_9abc_def0u64
        .wrapping_mul((c.mr * 131 + c.nr * 17 + c.groups * 7 + c.taps * 3 + 1) as u64);
    let a_len = (c.mr - 1) * c.a_row + (c.groups - 1) * c.a_g + (c.taps - 1) * c.a_k + 1;
    let b_len = (c.groups - 1) * c.b_g + (c.taps - 1) * c.b_row + (c.nr - 1) * c.b_col + 1;
    let a = lcg(&mut seed, a_len + 4);
    let b = lcg(&mut seed, b_len + 4);
    let ldc = c.nr + 3;
    let job = TileJob {
        mr: c.mr,
        nr: c.nr,
        groups: c.groups,
        taps: c.taps,
        a: &a,
        a_row: c.a_row,
        a_g: c.a_g,
        a_k: c.a_k,
        b: &b,
        b_g: c.b_g,
        b_row: c.b_row,
        b_col: c.b_col,
    };
    let name = format!(
        "mr={} nr={} g={} t={} b_col={} beta={beta}",
        c.mr, c.nr, c.groups, c.taps, c.b_col
    );
    if c.mr <= avx512::TIER.mr && c.nr <= avx512::TIER.nr && is_x86_feature_detected!("avx512f") {
        compare_tier(&format!("avx512 {name}"), &job, ldc, beta, avx512::tile);
    }
    if c.mr <= avx2::TIER.mr && c.nr <= avx2::TIER.nr && is_x86_feature_detected!("avx2") {
        compare_tier(&format!("avx2 {name}"), &job, ldc, beta, avx2::tile);
    }
}

fn case(mr: usize, nr: usize, b_col: usize, b_row: usize) -> Case {
    Case {
        mr,
        nr,
        groups: 3,
        taps: 5,
        a_row: 5 * 3,
        a_g: 5,
        a_k: 1,
        b_g: 2 * b_row,
        b_row,
        b_col,
    }
}

#[test]
fn tier_matches_scalar_contiguous() {
    for (mr, nr) in [(1, 1), (3, 5), (8, 16), (8, 32), (4, 16)] {
        let c = Case {
            mr,
            nr,
            groups: 1,
            taps: 7,
            a_row: 7,
            a_g: 0,
            a_k: 1,
            b_g: 0,
            b_row: nr,
            b_col: 1,
        };
        run_case(&c, 0.0);
        run_case(&case(mr, nr, 1, nr), 1.0);
    }
}

#[test]
fn tier_matches_scalar_strided() {
    // transposed A (a_k = mr), transposed B (b_col = taps), stride-2 windows
    let ta = Case {
        mr: 8,
        nr: 9,
        groups: 1,
        taps: 9,
        a_row: 1,
        a_g: 0,
        a_k: 8,
        b_g: 0,
        b_row: 1,
        b_col: 9,
    };
    run_case(&ta, 0.0);
    run_case(&case(5, 17, 1, 17), 0.0);
    run_case(&case(8, 32, 2, 2), 1.0);
    run_case(&case(6, 12, 2, 2), 0.0);
}

#[test]
fn tier_handles_dilation_like_overlap() {
    // conv1d stride 1: B rows overlap with a row step equal to the dilation.
    for dil in [1usize, 3, 5] {
        run_case(&case(8, 32, 1, dil), 0.0);
        run_case(&case(8, 32, 1, dil), 1.0);
    }
}

#[test]
fn tile_rejects_out_of_bounds_jobs() {
    let a = vec![0.0f32; 4];
    let b = vec![0.0f32; 4];
    let mut c = vec![0.0f32; 8];
    let job = TileJob {
        mr: 2,
        nr: 2,
        groups: 1,
        taps: 4,
        a: &a,
        a_row: 1,
        a_g: 0,
        a_k: 1,
        b: &b,
        b_g: 0,
        b_row: 4,
        b_col: 1,
    };
    assert!(
        super::tile(&job, &mut c, 2, 0.0).is_err(),
        "out-of-bounds B must be rejected"
    );
    let empty = TileJob {
        mr: 0,
        nr: 2,
        groups: 1,
        taps: 1,
        a: &a,
        a_row: 1,
        a_g: 0,
        a_k: 1,
        b: &b,
        b_g: 0,
        b_row: 1,
        b_col: 1,
    };
    assert!(
        super::tile(&empty, &mut c, 2, 0.0).is_err(),
        "empty tile must be rejected"
    );
}

#[test]
fn dispatch_uses_tier_shape() {
    let t = tier();
    assert!(t.mr >= 1 && t.nr >= 1);
    if is_x86_feature_detected!("avx512f") {
        assert_eq!(t, Tier { mr: 8, nr: 32 });
    }
}
