//! Parity tests for the wide micro-tile against a scalar reference.

use super::wide::{self, MR, NR, WideJob};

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

/// Scalar reference: `c = beta * c0 + A * B` for the same geometry.
fn reference(job: &WideJob<'_>, ldc: usize, beta: f32, c0: &[f32]) -> Vec<f32> {
    let mut c = c0.to_vec();
    for r in 0..job.mr {
        for j in 0..job.nr {
            let mut acc = 0.0f32;
            for kk in 0..job.k {
                acc += job.a[r * job.a_row + kk] * job.b[kk * job.b_row + j];
            }
            c[r * ldc + j] = beta * c[r * ldc + j] + acc;
        }
    }
    c
}

/// Geometry of one wide-tile parity case.
struct Case {
    mr: usize,
    nr: usize,
    k: usize,
    a_row: usize,
    b_row: usize,
}

fn check(case: &Case, ldc: usize, beta: f32) {
    let Case {
        mr,
        nr,
        k,
        a_row,
        b_row,
    } = *case;
    let mut seed = 0x51a7_2026_u64 ^ ((mr * 31 + nr * 7 + k) as u64);
    let a = lcg(&mut seed, mr * a_row + 3);
    let b = lcg(&mut seed, (k - 1) * b_row + nr);
    let c0: Vec<f32> = (0..mr * ldc).map(|i| (i as f32) * 0.125 - 1.0).collect();
    let job = WideJob {
        a: &a,
        a_row,
        b: &b,
        b_row,
        k,
        mr,
        nr,
    };
    let want = reference(&job, ldc, beta, &c0);
    let mut got = c0.clone();
    wide::tile(&job, &mut got, ldc, beta).expect("wide tile");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 2e-4 * (1.0 + w.abs());
        assert!(
            (g - w).abs() <= tol,
            "wide mr={mr} nr={nr} k={k} a_row={a_row} b_row={b_row} ldc={ldc} beta={beta} [{i}]: got {g}, want {w}, tol {tol}"
        );
    }
}

#[test]
fn wide_tile_matches_reference() {
    if !wide::available() {
        return;
    }
    for mr in 1..=MR {
        for nr in [1usize, 15, 16, 17, 32, 97, NR] {
            let cases = [
                (
                    Case {
                        mr,
                        nr,
                        k: 5,
                        a_row: 5,
                        b_row: nr + 4,
                    },
                    0.0,
                ),
                (
                    Case {
                        mr,
                        nr,
                        k: 9,
                        a_row: 12,
                        b_row: nr.max(3),
                    },
                    0.5,
                ),
                (
                    Case {
                        mr,
                        nr,
                        k: 1,
                        a_row: 1,
                        b_row: NR * 2,
                    },
                    1.0,
                ),
            ];
            for (case, beta) in &cases {
                check(case, NR, *beta);
            }
        }
    }
}

#[test]
fn wide_tile_rejects_out_of_bounds() {
    if !wide::available() {
        return;
    }
    let a = vec![1.0f32; 4];
    let b = vec![1.0f32; 8];
    let mut c = vec![0.0f32; 2 * NR];
    let job = WideJob {
        a: &a,
        a_row: 2,
        b: &b,
        b_row: NR,
        k: 3,
        mr: 2,
        nr: 32,
    };
    assert!(wide::tile(&job, &mut c, NR, 0.0).is_err());
    let big = WideJob {
        a: &a,
        a_row: 2,
        b: &b,
        b_row: NR,
        k: 1,
        mr: 3,
        nr: 32,
    };
    assert!(wide::tile(&big, &mut c, NR, 0.0).is_err());
}
