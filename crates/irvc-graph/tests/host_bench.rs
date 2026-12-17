//! Timing harness for host Transpose/Pad/Expand/Where (ignored diagnostic).
//!
//! Run with `taskset -c 0-11 cargo test --release -p irvc-graph --test
//! host_bench -- --ignored --nocapture`.

use std::time::Instant;

use irvc_core::Tensor;
use irvc_graph::{host_ops, host_tensor};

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

fn bench_transpose(shape: &[usize], perm: &[i64]) {
    let n: usize = shape.iter().product();
    let x = Tensor::new_f32(shape.to_vec(), ramp(n)).unwrap();
    let ms = best_ms(20, || {
        let o = host_ops::transpose(&x, Some(perm)).unwrap();
        std::hint::black_box(&o);
    });
    println!("transpose {shape:?} perm={perm:?}: {ms:.4} ms");
}

fn bench_pad(shape: &[usize], pads: &[i64]) {
    let n: usize = shape.iter().product();
    let x = Tensor::new_f32(shape.to_vec(), ramp(n)).unwrap();
    let ms = best_ms(20, || {
        let o = host_ops::pad(&x, pads, "constant", 0.0).unwrap();
        std::hint::black_box(&o);
    });
    println!("pad {shape:?} pads={pads:?}: {ms:.4} ms");
}

#[test]
#[ignore = "timing diagnostic for host ops"]
fn host_bench() {
    for perm in [[1i64, 0, 2], [0, 2, 1], [1, 2, 0], [2, 0, 1]] {
        bench_transpose(&[49, 12, 64], &perm);
    }
    bench_transpose(&[12, 49, 64], &[0, 2, 1]);
    bench_pad(&[1, 16, 64, 128], &[0; 8]);
    bench_pad(&[1, 16, 64, 128], &[0, 0, 1, 1, 0, 0, 1, 1]);
    bench_pad(&[1, 128, 8, 16], &[0, 0, 1, 1, 0, 0, 1, 1]);
    let x = Tensor::new_f32(vec![12, 1, 49], ramp(12 * 49)).unwrap();
    let ms = best_ms(50, || {
        let o = host_ops::expand(&x, &[1, 12, 1, 49]).unwrap();
        std::hint::black_box(&o);
    });
    println!("expand [12,1,49]->[1,12,1,49]: {ms:.4} ms");
    let cond =
        Tensor::new_bool(vec![12, 1, 49], (0..12 * 49).map(|i| i % 2 == 0).collect()).unwrap();
    let x = Tensor::new_f32(vec![12, 1, 49], ramp(12 * 49)).unwrap();
    let y = Tensor::new_f32(vec![12, 49, 49], ramp(12 * 49 * 49)).unwrap();
    let ms = best_ms(50, || {
        let o = host_tensor::where_sel(&cond, &x, &y).unwrap();
        std::hint::black_box(&o);
    });
    println!("where [12,1,49] vs [12,49,49]: {ms:.4} ms");
}
