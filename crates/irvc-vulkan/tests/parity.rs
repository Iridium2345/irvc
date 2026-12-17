//! Op-level parity: Vulkan backend vs CPU backend on identical inputs.
//!
//! Exercises the tiled conv/convtranspose/gemm shaders and the device-resident
//! execution path (device tensors uploaded once per op chain).

use irvc_backend::{
    Backend, BinaryOp, ConvAttr, ConvTransposeAttr, GemmAttr, GruAttr, LayerNormAttr, PoolAttr,
    ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_vulkan::VulkanBackend;

fn rng_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn check(label: &str, cpu: &Tensor, vk: &Tensor, tol: f32) {
    assert_eq!(cpu.shape, vk.shape, "{label}: shape mismatch");
    let d = max_diff(cpu.as_f32().unwrap(), vk.as_f32().unwrap());
    assert!(d <= tol, "{label}: max_abs_diff {d} > {tol}");
}

/// Skip guard: returns `None` when no Vulkan device is usable.
fn vk() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("skip: vulkan unavailable: {e}");
            None
        }
    }
}

#[test]
fn conv1d_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    for (cin, cout, k, lin, stride, pad, dil, group) in [
        (
            4usize, 6usize, 3usize, 11usize, 1usize, 1usize, 1usize, 1usize,
        ),
        (4, 6, 3, 12, 2, 1, 1, 1),
        (4, 6, 3, 15, 1, 2, 2, 1),
        (8, 8, 5, 13, 3, 0, 1, 2),
        (3, 96, 3, 17, 1, 1, 1, 1),
    ] {
        let x = Tensor::new_f32(vec![1, cin, lin], rng_f32(cin * lin, 1)).unwrap();
        let w = Tensor::new_f32(
            vec![cout, cin / group, k],
            rng_f32(cout * (cin / group) * k, 2),
        )
        .unwrap();
        let b = Tensor::new_f32(vec![cout], rng_f32(cout, 3)).unwrap();
        let attr = ConvAttr::conv1d(k, stride, pad, dil, group);
        let rc = cpu.conv(&x, &w, Some(&b), &attr).unwrap();
        let rv = vk.conv(&x, &w, Some(&b), &attr).unwrap();
        check(
            &format!(
                "conv1d cin={cin} cout={cout} k={k} lin={lin} s={stride} p={pad} d={dil} g={group}"
            ),
            &rc,
            &rv,
            2e-4,
        );
    }
}

#[test]
fn conv2d_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    for (cin, cout, k, h, wd, stride, pad, dil) in [
        (
            4usize, 6usize, 3usize, 7usize, 9usize, 1usize, 1usize, 1usize,
        ),
        (4, 6, 3, 8, 9, 2, 1, 1),
        (4, 8, 3, 9, 7, 1, 2, 2),
        (3, 64, 1, 5, 6, 1, 0, 1),
    ] {
        let x = Tensor::new_f32(vec![1, cin, h, wd], rng_f32(cin * h * wd, 11)).unwrap();
        let w = Tensor::new_f32(vec![cout, cin, k, k], rng_f32(cout * cin * k * k, 12)).unwrap();
        let b = Tensor::new_f32(vec![cout], rng_f32(cout, 13)).unwrap();
        let attr = ConvAttr {
            kernel_shape: vec![k, k],
            strides: vec![stride, stride],
            pads: vec![pad, pad, pad, pad],
            dilations: vec![dil, dil],
            group: 1,
        };
        let rc = cpu.conv(&x, &w, Some(&b), &attr).unwrap();
        let rv = vk.conv(&x, &w, Some(&b), &attr).unwrap();
        check(
            &format!("conv2d cin={cin} cout={cout} k={k} {h}x{wd} s={stride} p={pad} d={dil}"),
            &rc,
            &rv,
            2e-4,
        );
    }
}

#[test]
fn conv_transpose_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    // 1-D
    for (cin, cout, k, lin, stride, pad, out_pad) in [
        (4usize, 6usize, 4usize, 7usize, 2usize, 1usize, 0usize),
        (4, 6, 4, 7, 2, 1, 1),
        (4, 6, 3, 9, 1, 0, 0),
        (2, 64, 16, 5, 10, 3, 0),
    ] {
        let x = Tensor::new_f32(vec![1, cin, lin], rng_f32(cin * lin, 21)).unwrap();
        let w = Tensor::new_f32(vec![cin, cout, k], rng_f32(cin * cout * k, 22)).unwrap();
        let b = Tensor::new_f32(vec![cout], rng_f32(cout, 23)).unwrap();
        let attr = ConvTransposeAttr {
            kernel_shape: vec![k],
            strides: vec![stride],
            pads: vec![pad, pad],
            dilations: vec![1],
            group: 1,
            output_padding: vec![out_pad],
        };
        let rc = cpu.conv_transpose(&x, &w, Some(&b), &attr).unwrap();
        let rv = vk.conv_transpose(&x, &w, Some(&b), &attr).unwrap();
        check(
            &format!("deconv1d cin={cin} cout={cout} k={k} s={stride} p={pad} op={out_pad}"),
            &rc,
            &rv,
            2e-4,
        );
    }
    // 2-D
    for (cin, cout, k, h, wd, stride, pad) in [
        (4usize, 6usize, 3usize, 5usize, 6usize, 2usize, 1usize),
        (3, 32, 2, 4, 5, 2, 0),
    ] {
        let x = Tensor::new_f32(vec![1, cin, h, wd], rng_f32(cin * h * wd, 31)).unwrap();
        let w = Tensor::new_f32(vec![cin, cout, k, k], rng_f32(cin * cout * k * k, 32)).unwrap();
        let attr = ConvTransposeAttr {
            kernel_shape: vec![k, k],
            strides: vec![stride, stride],
            pads: vec![pad, pad, pad, pad],
            dilations: vec![1, 1],
            group: 1,
            output_padding: vec![0, 0],
        };
        let rc = cpu.conv_transpose(&x, &w, None, &attr).unwrap();
        let rv = vk.conv_transpose(&x, &w, None, &attr).unwrap();
        check(
            &format!("deconv2d cin={cin} cout={cout} k={k}"),
            &rc,
            &rv,
            2e-4,
        );
    }
}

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

#[test]
fn elementwise_norm_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    let x = Tensor::new_f32(vec![2, 5, 7], rng_f32(70, 61)).unwrap();
    for op in [
        UnaryOp::Neg,
        UnaryOp::Exp,
        UnaryOp::Sqrt,
        UnaryOp::Erf,
        UnaryOp::Tanh,
        UnaryOp::Sigmoid,
        UnaryOp::Relu,
        UnaryOp::LeakyRelu(0.1),
        UnaryOp::Sin,
    ] {
        let inp = if op == UnaryOp::Sqrt || op == UnaryOp::Erf {
            Tensor::new_f32(
                x.shape.clone(),
                x.as_f32().unwrap().iter().map(|v| v.abs() + 0.1).collect(),
            )
            .unwrap()
        } else {
            x.clone()
        };
        let rc = cpu.unary(op, &inp).unwrap();
        let rv = vk.unary(op, &inp).unwrap();
        check(&format!("unary {op:?}"), &rc, &rv, 5e-5);
    }
    let y = Tensor::new_f32(vec![1, 5, 7], rng_f32(35, 62)).unwrap();
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Mod,
    ] {
        let rc = cpu.binary(op, &x, &y).unwrap();
        let rv = vk.binary(op, &x, &y).unwrap();
        check(&format!("binary {op:?}"), &rc, &rv, 1e-4);
    }
    for (axes, keepdims, op) in [
        (vec![1usize], true, ReduceOp::Mean),
        (vec![1usize, 2], false, ReduceOp::Sum),
        (vec![0usize], false, ReduceOp::Mean),
    ] {
        let rc = cpu.reduce(op, &x, &axes, keepdims).unwrap();
        let rv = vk.reduce(op, &x, &axes, keepdims).unwrap();
        check(&format!("reduce {op:?} {axes:?}"), &rc, &rv, 1e-4);
    }
    let rc = cpu.softmax(&x, 2).unwrap();
    let rv = vk.softmax(&x, 2).unwrap();
    check("softmax", &rc, &rv, 1e-5);
    let s = Tensor::new_f32(vec![7], rng_f32(7, 63)).unwrap();
    let b = Tensor::new_f32(vec![7], rng_f32(7, 64)).unwrap();
    let attr = LayerNormAttr {
        axis: -1,
        eps: 1e-5,
    };
    let rc = cpu.layer_norm(&x, &s, &b, &attr).unwrap();
    let rv = vk.layer_norm(&x, &s, &b, &attr).unwrap();
    check("layernorm", &rc, &rv, 1e-5);
    let sc = Tensor::new_f32(vec![5], rng_f32(5, 65)).unwrap();
    let bc = Tensor::new_f32(vec![5], rng_f32(5, 66)).unwrap();
    let rc = cpu.instance_norm(&x, &sc, &bc, 1e-5).unwrap();
    let rv = vk.instance_norm(&x, &sc, &bc, 1e-5).unwrap();
    check("instancenorm", &rc, &rv, 1e-5);
}

#[test]
fn pool_resize_gru_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    let x = Tensor::new_f32(vec![1, 3, 7, 8], rng_f32(168, 71)).unwrap();
    let pool = PoolAttr {
        kernel_shape: vec![2, 2],
        strides: vec![2, 2],
        pads: vec![0, 0, 0, 0],
    };
    let rc = cpu.average_pool(&x, &pool).unwrap();
    let rv = vk.average_pool(&x, &pool).unwrap();
    check("avgpool", &rc, &rv, 1e-5);
    let resize = ResizeAttr {
        mode: "nearest".into(),
        coordinate_transformation_mode: "asymmetric".into(),
        nearest_mode: "floor".into(),
    };
    let y = Tensor::new_f32(vec![1, 2, 4], rng_f32(8, 72)).unwrap();
    let rc = cpu.resize(&y, &[1.0, 1.0, 2.0], &resize).unwrap();
    let rv = vk.resize(&y, &[1.0, 1.0, 2.0], &resize).unwrap();
    check("resize", &rc, &rv, 1e-5);
    let seq = 4usize;
    let batch = 2usize;
    let input = 6usize;
    let h = 5usize;
    let dirs = 2usize;
    let gx = Tensor::new_f32(vec![seq, batch, input], rng_f32(seq * batch * input, 73)).unwrap();
    let gw = Tensor::new_f32(vec![dirs, 3 * h, input], rng_f32(dirs * 3 * h * input, 74)).unwrap();
    let gr = Tensor::new_f32(vec![dirs, 3 * h, h], rng_f32(dirs * 3 * h * h, 75)).unwrap();
    let gb = Tensor::new_f32(vec![dirs, 6 * h], rng_f32(dirs * 6 * h, 76)).unwrap();
    let attr = GruAttr {
        hidden_size: h,
        direction: "bidirectional".into(),
        linear_before_reset: false,
        layout: 0,
    };
    let oc = cpu.gru(&gx, &gw, &gr, &gb, &attr).unwrap();
    let ov = vk.gru(&gx, &gw, &gr, &gb, &attr).unwrap();
    check("gru y", &oc.y, &ov.y, 2e-4);
    check("gru y_h", &oc.y_h, &ov.y_h, 2e-4);
}
