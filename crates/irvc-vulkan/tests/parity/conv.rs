//! Conv / ConvTranspose parity tests.

use irvc_backend::{Backend, ConvAttr, ConvTransposeAttr, Epilogue};
use irvc_core::Tensor;
use irvc_cpu::CpuBackend;
use irvc_vulkan::VulkanBackend;

use crate::{check, rng_f32, vk};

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
            epilogue: Epilogue::None,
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

fn check_deconv1d(cpu: &CpuBackend, vk: &VulkanBackend) {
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
}

fn check_deconv2d(cpu: &CpuBackend, vk: &VulkanBackend) {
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
fn conv_transpose_parity() {
    let Some(vk) = vk() else { return };
    let cpu = CpuBackend;
    check_deconv1d(&cpu, &vk);
    check_deconv2d(&cpu, &vk);
}
