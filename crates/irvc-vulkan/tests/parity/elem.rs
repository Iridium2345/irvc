//! Elementwise, normalization, pooling, resize and GRU parity tests.

use irvc_backend::{
    Backend, BinaryOp, GruAttr, LayerNormAttr, PoolAttr, ReduceOp, ResizeAttr, UnaryOp,
};
use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_vulkan::VulkanBackend;

use crate::{check, rng_f32, vk};

fn check_unary(cpu: &CpuBackend, vk: &VulkanBackend, x: &Tensor) {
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
}

fn check_binary(cpu: &CpuBackend, vk: &VulkanBackend, x: &Tensor) {
    let y = Tensor::new_f32(vec![1, 5, 7], rng_f32(35, 62)).unwrap();
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Mod,
    ] {
        let rc = cpu.binary(op, x, &y).unwrap();
        let rv = vk.binary(op, x, &y).unwrap();
        check(&format!("binary {op:?}"), &rc, &rv, 1e-4);
    }
}

fn check_reductions(cpu: &CpuBackend, vk: &VulkanBackend, x: &Tensor) {
    for (axes, keepdims, op) in [
        (vec![1usize], true, ReduceOp::Mean),
        (vec![1usize, 2], false, ReduceOp::Sum),
        (vec![0usize], false, ReduceOp::Mean),
    ] {
        let rc = cpu.reduce(op, x, &axes, keepdims).unwrap();
        let rv = vk.reduce(op, x, &axes, keepdims).unwrap();
        check(&format!("reduce {op:?} {axes:?}"), &rc, &rv, 1e-4);
    }
    let rc = cpu.softmax(x, 2).unwrap();
    let rv = vk.softmax(x, 2).unwrap();
    check("softmax", &rc, &rv, 1e-5);
}

fn check_norms(cpu: &CpuBackend, vk: &VulkanBackend, x: &Tensor) {
    let s = Tensor::new_f32(vec![7], rng_f32(7, 63)).unwrap();
    let b = Tensor::new_f32(vec![7], rng_f32(7, 64)).unwrap();
    let attr = LayerNormAttr {
        axis: -1,
        eps: 1e-5,
    };
    let rc = cpu.layer_norm(x, &s, &b, &attr).unwrap();
    let rv = vk.layer_norm(x, &s, &b, &attr).unwrap();
    check("layernorm", &rc, &rv, 1e-5);
    let sc = Tensor::new_f32(vec![5], rng_f32(5, 65)).unwrap();
    let bc = Tensor::new_f32(vec![5], rng_f32(5, 66)).unwrap();
    let rc = cpu.instance_norm(x, &sc, &bc, 1e-5).unwrap();
    let rv = vk.instance_norm(x, &sc, &bc, 1e-5).unwrap();
    check("instancenorm", &rc, &rv, 1e-5);
}

#[test]
fn elementwise_norm_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    let x = Tensor::new_f32(vec![2, 5, 7], rng_f32(70, 61)).unwrap();
    check_unary(&cpu, &vk, &x);
    check_binary(&cpu, &vk, &x);
    check_reductions(&cpu, &vk, &x);
    check_norms(&cpu, &vk, &x);
}

fn check_gru(cpu: &CpuBackend, vk: &VulkanBackend) {
    let (seq, batch, input, h, dirs) = (4usize, 2usize, 6usize, 5usize, 2usize);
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
    check_gru(&cpu, &vk);
}
