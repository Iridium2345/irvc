//! MatMul and Gemm parity tests.

use irvc_backend::{Backend, GemmAttr};
use irvc_core::Tensor;
use irvc_cpu::CpuBackend;

use crate::{check, rng_f32, vk};

#[test]
fn matmul_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    for (sa, sb) in [
        (vec![5usize, 7usize], vec![7, 9]),
        (vec![3, 5, 7], vec![7, 4]),
        (vec![2, 3, 5, 7], vec![1, 7, 4]),
        (vec![7usize], vec![7, 6]),
        (vec![5, 7], vec![7usize]),
    ] {
        let an: usize = sa.iter().product();
        let bn: usize = sb.iter().product();
        let a = Tensor::new_f32(sa.clone(), rng_f32(an, 41)).unwrap();
        let b = Tensor::new_f32(sb.clone(), rng_f32(bn, 42)).unwrap();
        let rc = cpu.matmul(&a, &b).unwrap();
        let rv = vk.matmul(&a, &b).unwrap();
        check(&format!("matmul {sa:?}x{sb:?}"), &rc, &rv, 2e-4);
    }
}

#[test]
fn gemm_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    for (m, k, n, trans_a, trans_b, alpha, beta, with_c) in [
        (
            8usize, 12usize, 10usize, false, false, 1.0f32, 1.0f32, false,
        ),
        (8, 12, 10, true, false, 1.0, 0.0, false),
        (8, 12, 10, false, true, 0.5, 0.5, true),
        (0, 0, 0, false, false, 1.0, 1.0, false),
    ] {
        let (m, k, n) = if m == 0 { (5, 9, 7) } else { (m, k, n) };
        let a_shape = if trans_a { vec![k, m] } else { vec![m, k] };
        let b_shape = if trans_b { vec![n, k] } else { vec![k, n] };
        let a = Tensor::new_f32(a_shape.clone(), rng_f32(a_shape.iter().product(), 51)).unwrap();
        let b = Tensor::new_f32(b_shape.clone(), rng_f32(b_shape.iter().product(), 52)).unwrap();
        let c = if with_c {
            Some(Tensor::new_f32(vec![m, n], rng_f32(m * n, 53)).unwrap())
        } else {
            None
        };
        let attr = GemmAttr {
            alpha,
            beta,
            trans_a,
            trans_b,
        };
        let rc = cpu.gemm(&a, &b, c.as_ref(), &attr).unwrap();
        let rv = vk.gemm(&a, &b, c.as_ref(), &attr).unwrap();
        check(
            &format!("gemm m={m} k={k} n={n} ta={trans_a} tb={trans_b} c={with_c}"),
            &rc,
            &rv,
            2e-4,
        );
    }
}
