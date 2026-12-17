//! Independent parity tests for CPU AveragePool.

mod common;

use common::{assert_close, lcg};
use irvc_backend::PoolAttr;
use irvc_core::{Error, Tensor};
use irvc_cpu::norm::average_pool;

#[derive(Clone, Copy)]
struct PoolCfg {
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 4],
}

fn out_dim(in_len: usize, pads: (usize, usize), k: usize, stride: usize) -> usize {
    (in_len + pads.0 + pads.1 - k) / stride + 1
}

fn out_hw(c: &PoolCfg) -> (usize, usize) {
    (
        out_dim(c.h, (c.p[0], c.p[2]), c.k[0], c.s[0]),
        out_dim(c.w, (c.p[1], c.p[3]), c.k[1], c.s[1]),
    )
}

fn ref_average_pool(c: &PoolCfg, x: &[f32]) -> Vec<f32> {
    let (oh_n, ow_n) = out_hw(c);
    let mut y = vec![0.0f32; c.n * c.c * oh_n * ow_n];
    for ni in 0..c.n {
        for ch in 0..c.c {
            for oh in 0..oh_n {
                for ow in 0..ow_n {
                    let mut sum = 0.0f32;
                    let mut cnt = 0usize;
                    for ki in 0..c.k[0] {
                        let ih = (oh * c.s[0] + ki) as isize - c.p[0] as isize;
                        if ih < 0 || ih >= c.h as isize {
                            continue;
                        }
                        for kj in 0..c.k[1] {
                            let iw = (ow * c.s[1] + kj) as isize - c.p[1] as isize;
                            if iw < 0 || iw >= c.w as isize {
                                continue;
                            }
                            sum += x[((ni * c.c + ch) * c.h + ih as usize) * c.w + iw as usize];
                            cnt += 1;
                        }
                    }
                    y[((ni * c.c + ch) * oh_n + oh) * ow_n + ow] =
                        if cnt > 0 { sum / cnt as f32 } else { 0.0 };
                }
            }
        }
    }
    y
}

fn check_pool(c: PoolCfg) {
    let (oh_n, ow_n) = out_hw(&c);
    let mut seed = 0x1234_5679_u64 ^ (c.h as u64 * 31 + c.w as u64 * 17 + c.k[0] as u64);
    let x = lcg(&mut seed, c.n * c.c * c.h * c.w);
    let xt = Tensor::new_f32(vec![c.n, c.c, c.h, c.w], x.clone()).unwrap();
    let attr = PoolAttr {
        kernel_shape: c.k.to_vec(),
        strides: c.s.to_vec(),
        pads: c.p.to_vec(),
    };
    let got = average_pool(&xt, &attr).unwrap();
    assert_eq!(got.shape, vec![c.n, c.c, oh_n, ow_n]);
    let what = format!(
        "pool k={:?} s={:?} p={:?} in={}x{}x{}x{}",
        c.k, c.s, c.p, c.n, c.c, c.h, c.w
    );
    assert_close(&what, got.as_f32().unwrap(), &ref_average_pool(&c, &x));
    let again = average_pool(&xt, &attr).unwrap();
    assert_eq!(
        got.as_f32().unwrap(),
        again.as_f32().unwrap(),
        "{what}: not deterministic"
    );
}

fn base() -> PoolCfg {
    PoolCfg {
        n: 1,
        c: 3,
        h: 6,
        w: 8,
        k: [2, 2],
        s: [2, 2],
        p: [0, 0, 0, 0],
    }
}

#[test]
fn pool_rmvpe_2x2_stride2() {
    let mut c = base();
    c.c = 16;
    c.h = 16;
    c.w = 32;
    check_pool(c);
    let mut odd = base();
    odd.h = 5;
    odd.w = 7;
    check_pool(odd);
    let mut batch = base();
    batch.n = 2;
    batch.c = 4;
    check_pool(batch);
}

#[test]
fn pool_padded_and_overlapping_windows() {
    let mut c = base();
    c.k = [3, 3];
    c.s = [1, 1];
    c.p = [1, 1, 1, 1];
    check_pool(c);
    let mut asym = base();
    asym.k = [3, 3];
    asym.s = [2, 2];
    asym.p = [1, 0, 2, 1];
    check_pool(asym);
    let mut thin = base();
    thin.k = [1, 3];
    thin.s = [1, 2];
    thin.p = [0, 1, 0, 1];
    check_pool(thin);
    let mut big = base();
    big.k = [3, 2];
    big.s = [2, 1];
    big.p = [1, 0, 1, 0];
    check_pool(big);
}

#[test]
fn pool_rejects_rank_not_4() {
    let x = Tensor::new_f32(vec![1, 4, 4], vec![0.0; 16]).unwrap();
    let attr = PoolAttr {
        kernel_shape: vec![2, 2],
        strides: vec![2, 2],
        pads: vec![0, 0, 0, 0],
    };
    let err = average_pool(&x, &attr).unwrap_err();
    assert!(matches!(err, Error::UnsupportedOp(_)), "{err:?}");
}
