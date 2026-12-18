//! Parity tests for the narrow micro-tile against a scalar reference.

use super::narrow::{self, MR, NR, NarrowJob};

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

/// Geometry of one narrow-tile parity case.
struct Case {
    mr: usize,
    nr: usize,
    k: usize,
    a_row: usize,
    b_row: usize,
}

/// Scalar reference: `c = A * B` for the same geometry.
fn reference(job: &NarrowJob<'_>, ldc: usize, c0: &[f32]) -> Vec<f32> {
    let mut c = c0.to_vec();
    for r in 0..job.mr {
        for j in 0..job.nr {
            let mut acc = 0.0f32;
            for kk in 0..job.k {
                acc += job.a[r * job.a_row + kk] * job.b[kk * job.b_row + j];
            }
            c[r * ldc + j] = acc;
        }
    }
    c
}

fn check(case: &Case, ldc: usize) {
    let Case {
        mr,
        nr,
        k,
        a_row,
        b_row,
    } = *case;
    let mut seed = 0x0a11_7e5e_u64 ^ ((mr * 31 + nr * 7 + k) as u64);
    let a = lcg(&mut seed, mr * a_row + 3);
    let b = lcg(&mut seed, (k - 1) * b_row + nr);
    let c0: Vec<f32> = (0..mr * ldc).map(|i| (i as f32) * 0.125 - 1.0).collect();
    let job = NarrowJob {
        a: &a,
        a_row,
        b: &b,
        b_row,
        k,
        mr,
        nr,
    };
    let want = reference(&job, ldc, &c0);
    let mut got = c0.clone();
    narrow::tile(&job, &mut got, ldc).expect("narrow tile");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 2e-4 * (1.0 + w.abs());
        assert!(
            (g - w).abs() <= tol,
            "narrow mr={mr} nr={nr} k={k} a_row={a_row} b_row={b_row} ldc={ldc} [{i}]: got {g}, want {w}, tol {tol}"
        );
    }
    for (i, &unchanged) in c0.iter().enumerate() {
        let r = i / ldc;
        let j = i % ldc;
        if r >= mr || j >= nr {
            assert!(
                got[i] == unchanged,
                "narrow tile wrote outside its {}x{} window at [{i}]",
                mr,
                nr
            );
        }
    }
}

#[test]
fn narrow_tile_matches_reference() {
    if !narrow::available() {
        return;
    }
    for mr in 1..=MR {
        for nr in 1..=NR {
            let cases = [
                Case {
                    mr,
                    nr,
                    k: 5,
                    a_row: 5,
                    b_row: nr + 4,
                },
                Case {
                    mr,
                    nr,
                    k: 9,
                    a_row: 12,
                    b_row: nr.max(1),
                },
                Case {
                    mr,
                    nr,
                    k: 1,
                    a_row: 1,
                    b_row: NR * 2,
                },
            ];
            for case in &cases {
                check(case, NR);
                check(case, ldc_wide(nr));
            }
        }
    }
}

/// Row stride past the tile window so the test also proves writes stay inside
/// the valid columns.
fn ldc_wide(nr: usize) -> usize {
    nr + 3
}

#[test]
fn narrow_tile_rejects_out_of_bounds() {
    if !narrow::available() {
        return;
    }
    let a = vec![1.0f32; 4];
    let b = vec![1.0f32; 8];
    let mut c = vec![0.0f32; MR * NR];
    let job = NarrowJob {
        a: &a,
        a_row: 1,
        b: &b,
        b_row: NR,
        k: 4,
        mr: 2,
        nr: 8,
    };
    assert!(narrow::tile(&job, &mut c, NR).is_err());
    let big = NarrowJob {
        a: &a,
        a_row: 1,
        b: &b,
        b_row: NR,
        k: 1,
        mr: 2,
        nr: 9,
    };
    assert!(narrow::tile(&big, &mut c, NR).is_err());
    let tall = NarrowJob {
        a: &a,
        a_row: 1,
        b: &b,
        b_row: NR,
        k: 1,
        mr: 9,
        nr: 4,
    };
    assert!(narrow::tile(&tall, &mut c, NR).is_err());
}
