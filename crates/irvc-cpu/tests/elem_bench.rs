//! Timing harness for elementwise/broadcast/reduce kernels (ignored diagnostic).
//!
//! Run with `taskset -c 0-11 cargo test --release -p irvc-cpu --test elem_bench
//! -- --ignored --nocapture`.

use std::time::Instant;

use irvc_backend::{BinaryOp, ReduceOp, UnaryOp};
use irvc_core::Tensor;
use irvc_cpu::elem;

fn best_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        best = best.min(ms);
    }
    best
}

fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.013).sin() * 1.5).collect()
}

fn bench_un(name: &str, op: UnaryOp, n: usize) {
    let x = Tensor::new_f32(vec![n], ramp(n)).unwrap();
    let ms = best_ms(20, || {
        let o = elem::unary(op, &x).unwrap();
        std::hint::black_box(&o);
    });
    println!(
        "unary {name:12} n={n:7}: {ms:8.4} ms ({:.2} ns/el)",
        ms * 1e6 / n as f64
    );
}

fn bench_bin(name: &str, op: BinaryOp, a_shape: Vec<usize>, b_shape: Vec<usize>) {
    let an: usize = a_shape.iter().product();
    let bn: usize = b_shape.iter().product();
    let a = Tensor::new_f32(a_shape, ramp(an)).unwrap();
    let b = Tensor::new_f32(b_shape, ramp(bn).iter().map(|v| v + 2.0).collect()).unwrap();
    let ms = best_ms(20, || {
        let o = elem::binary(op, &a, &b).unwrap();
        std::hint::black_box(&o);
    });
    println!("binary {name:28}: {ms:8.4} ms");
}

fn bench_reduce(shape: &[usize], axes: &[usize]) {
    let n: usize = shape.iter().product();
    let x = Tensor::new_f32(shape.to_vec(), ramp(n)).unwrap();
    let ms = best_ms(20, || {
        let o = elem::reduce(ReduceOp::Mean, &x, axes, true).unwrap();
        std::hint::black_box(&o);
    });
    println!("reduce mean {shape:?} axes={axes:?}: {ms:8.4} ms");
}

#[test]
#[ignore = "timing diagnostic for elementwise kernels"]
fn elem_bench() {
    bench_unary();
    bench_binary();
    bench_reduce_shape();
}

fn bench_unary() {
    for n in [4096usize, 37_632, 150_528, 1_637_888] {
        bench_un("Relu", UnaryOp::Relu, n);
        bench_un("Erf", UnaryOp::Erf, n);
        bench_un("Exp", UnaryOp::Exp, n);
    }
    bench_un("Tanh", UnaryOp::Tanh, 150_528);
    bench_un("Sigmoid", UnaryOp::Sigmoid, 150_528);
    bench_un("Sqrt", UnaryOp::Sqrt, 150_528);
}

fn bench_binary() {
    let cases: [(&str, BinaryOp, [usize; 3], [usize; 3]); 7] = [
        ("Add same 37632", BinaryOp::Add, [49, 1, 768], [49, 1, 768]),
        (
            "Add same 150528",
            BinaryOp::Add,
            [49, 1, 3072],
            [49, 1, 3072],
        ),
        ("Add suffix 37632", BinaryOp::Add, [49, 1, 768], [1, 1, 768]),
        ("Add scalar 150528", BinaryOp::Add, [49, 1, 3072], [1, 1, 1]),
        (
            "Div mid-bcast 37632",
            BinaryOp::Div,
            [49, 1, 768],
            [49, 1, 1],
        ),
        (
            "Add mid-bcast 28812",
            BinaryOp::Add,
            [12, 49, 49],
            [12, 1, 49],
        ),
        ("Pow scalar 37632", BinaryOp::Pow, [49, 1, 768], [1, 1, 1]),
    ];
    for (name, op, asz, bsz) in cases {
        bench_bin(name, op, asz.to_vec(), bsz.to_vec());
    }
}

fn bench_reduce_shape() {
    bench_reduce(&[49, 1, 768], &[2]);
    bench_reduce(&[1, 512, 3199], &[1, 2]);
}
