//! matmul / gemm parity against independent dense references.

mod common;

use common::{assert_close, lcg};
use irvc_backend::GemmAttr;
use irvc_core::Tensor;
use irvc_cpu::gemm::{gemm, matmul};

fn naive_matmul(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for kk in 0..k {
                s += a[i * k + kk] * b[kk * n + j];
            }
            want[i * n + j] = s;
        }
    }
    want
}

#[test]
fn matmul_matches_reference() {
    let mut seed = 7u64;
    for (m, n, k) in [
        (1, 1, 1),
        (3, 5, 7),
        (9, 33, 17),
        (16, 32, 64),
        (17, 19, 23),
        (128, 96, 48),
        // Small token counts: fewer row tasks than worker threads, so the
        // column-band split (`product_cols`) is the path taken.
        (1, 256, 64),
        (2, 512, 33),
        (3, 96, 17),
    ] {
        let a = lcg(&mut seed, m * k);
        let b = lcg(&mut seed, k * n);
        let at = Tensor::new_f32(vec![m, k], a.clone()).unwrap();
        let bt = Tensor::new_f32(vec![k, n], b.clone()).unwrap();
        let out = matmul(&at, &bt).unwrap();
        let want = naive_matmul(&a, &b, m, n, k);
        assert_eq!(out.shape, vec![m, n]);
        assert_close(&format!("matmul {m}x{n}x{k}"), out.as_f32().unwrap(), &want);
    }
}

#[test]
fn batched_matmul_matches_reference() {
    let mut seed = 21u64;
    // [batch, 1, k] x [k, n]: the flattened single-row batch path
    let (batch, k, n) = (5usize, 7usize, 4usize);
    let a = lcg(&mut seed, batch * k);
    let b = lcg(&mut seed, k * n);
    let at = Tensor::new_f32(vec![batch, 1, k], a.clone()).unwrap();
    let bt = Tensor::new_f32(vec![k, n], b.clone()).unwrap();
    let out = matmul(&at, &bt).unwrap();
    assert_eq!(out.shape, vec![batch, 1, n]);
    let want = naive_matmul(&a, &b, batch, n, k);
    assert_close("batched 1-row", out.as_f32().unwrap(), &want);

    // [batch, m, k] x [batch, k, n] with independent right operands
    let (b2, m, k2, n2) = (3usize, 4usize, 5usize, 6usize);
    let a2 = lcg(&mut seed, b2 * m * k2);
    let b2v = lcg(&mut seed, b2 * k2 * n2);
    let at2 = Tensor::new_f32(vec![b2, m, k2], a2.clone()).unwrap();
    let bt2 = Tensor::new_f32(vec![b2, k2, n2], b2v.clone()).unwrap();
    let out2 = matmul(&at2, &bt2).unwrap();
    assert_eq!(out2.shape, vec![b2, m, n2]);
    let mut want2 = Vec::new();
    for bi in 0..b2 {
        let a_part = &a2[bi * m * k2..(bi + 1) * m * k2];
        let b_part = &b2v[bi * k2 * n2..(bi + 1) * k2 * n2];
        want2.extend(naive_matmul(a_part, b_part, m, n2, k2));
    }
    assert_close("batched square", out2.as_f32().unwrap(), &want2);
}

#[test]
fn gemm_matches_reference() {
    let mut seed = 99u64;
    for (trans_a, trans_b) in [(false, false), (true, false), (false, true), (true, true)] {
        let (m, n, k) = (11usize, 7usize, 13usize);
        let a = lcg(&mut seed, m * k);
        let b = lcg(&mut seed, k * n);
        let cvec = lcg(&mut seed, n);
        let a_shape = if trans_a { vec![k, m] } else { vec![m, k] };
        let b_shape = if trans_b { vec![n, k] } else { vec![k, n] };
        let at = Tensor::new_f32(a_shape, a.clone()).unwrap();
        let bt = Tensor::new_f32(b_shape, b.clone()).unwrap();
        let ct = Tensor::new_f32(vec![n], cvec.clone()).unwrap();
        let attr = GemmAttr {
            alpha: 0.75,
            beta: 1.25,
            trans_a,
            trans_b,
        };
        let out = gemm(&at, &bt, Some(&ct), &attr).unwrap();
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for kk in 0..k {
                    let av = if trans_a {
                        a[kk * m + i]
                    } else {
                        a[i * k + kk]
                    };
                    let bv = if trans_b {
                        b[j * k + kk]
                    } else {
                        b[kk * n + j]
                    };
                    s += av * bv;
                }
                want[i * n + j] = 0.75 * s + 1.25 * cvec[j];
            }
        }
        assert_close(
            &format!("gemm trans_a={trans_a} trans_b={trans_b}"),
            out.as_f32().unwrap(),
            &want,
        );
    }
}

#[test]
fn skinny_matmul_matches_reference() {
    let mut seed = 123u64;
    for (m, n, k) in [
        (33usize, 768usize, 768usize),
        (49, 768, 3072),
        (7, 1024, 640),
        (2, 777, 520),
        (56, 768, 512),
    ] {
        let a = lcg(&mut seed, m * k);
        let b = lcg(&mut seed, k * n);
        let at = Tensor::new_f32(vec![m, k], a.clone()).unwrap();
        let bt = Tensor::new_f32(vec![k, n], b.clone()).unwrap();
        let out = matmul(&at, &bt).unwrap();
        let want = naive_matmul(&a, &b, m, n, k);
        assert_close(&format!("skinny {m}x{n}x{k}"), out.as_f32().unwrap(), &want);
        let again = matmul(&at, &bt).unwrap();
        assert_eq!(
            out.as_f32().unwrap(),
            again.as_f32().unwrap(),
            "skinny {m}x{n}x{k} must be deterministic"
        );
    }
}

#[test]
fn narrow_matmul_matches_reference() {
    let mut seed = 777u64;
    for (m, n, k) in [
        (32usize, 8usize, 72usize),
        (17, 5, 131),
        (64, 1, 64),
        (9, 8, 63),
    ] {
        let a = lcg(&mut seed, m * k);
        let b = lcg(&mut seed, k * n);
        let at = Tensor::new_f32(vec![m, k], a.clone()).unwrap();
        let bt = Tensor::new_f32(vec![k, n], b.clone()).unwrap();
        let out = matmul(&at, &bt).unwrap();
        let want = naive_matmul(&a, &b, m, n, k);
        assert_close(&format!("narrow {m}x{n}x{k}"), out.as_f32().unwrap(), &want);
        let again = matmul(&at, &bt).unwrap();
        assert_eq!(
            out.as_f32().unwrap(),
            again.as_f32().unwrap(),
            "narrow {m}x{n}x{k} must be deterministic"
        );
    }
}

#[test]
fn matmul_rejects_bad_shapes() {
    let a = Tensor::new_f32(vec![4, 3], vec![0.0; 12]).unwrap();
    let b = Tensor::new_f32(vec![5, 2], vec![0.0; 10]).unwrap();
    assert!(matmul(&a, &b).is_err(), "K mismatch must be rejected");
    let c = Tensor::new_f32(vec![2, 3, 4], vec![0.0; 24]).unwrap();
    assert!(
        gemm(
            &a,
            &c,
            None,
            &GemmAttr {
                alpha: 1.0,
                beta: 0.0,
                trans_a: false,
                trans_b: false,
            }
        )
        .is_err(),
        "gemm must reject 3-D inputs"
    );
}
