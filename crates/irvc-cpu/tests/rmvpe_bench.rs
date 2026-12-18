//! Timing harness for the RMVPE CPU kernel shapes (ignored diagnostic).
//!
//! Run with `taskset -c 0-11 cargo test --release -p irvc-cpu --test rmvpe_bench
//! -- --ignored --nocapture`.

mod common;

use std::time::Instant;

use common::lcg;
use irvc_backend::{ConvAttr, Epilogue, GruAttr, PoolAttr};
use irvc_core::Tensor;
use irvc_cpu::conv::conv;
use irvc_cpu::gru::gru;
use irvc_cpu::norm::average_pool;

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

struct ConvShape {
    cout: usize,
    cin: usize,
    h: usize,
    w: usize,
    k: usize,
}

fn bench_conv(shape: ConvShape, reps: usize) {
    let ConvShape { cout, cin, h, w, k } = shape;
    let mut seed = 0x1234_5678_u64 ^ (cout as u64 * 31 + h as u64 * 7 + w as u64);
    let x = Tensor::new_f32(vec![1, cin, h, w], lcg(&mut seed, cin * h * w)).unwrap();
    let wt = Tensor::new_f32(vec![cout, cin, k, k], lcg(&mut seed, cout * cin * k * k)).unwrap();
    let b = Tensor::new_f32(vec![cout], lcg(&mut seed, cout)).unwrap();
    let pad = (k - 1) / 2;
    let attr = ConvAttr {
        kernel_shape: vec![k, k],
        strides: vec![1, 1],
        pads: vec![pad, pad, pad, pad],
        dilations: vec![1, 1],
        group: 1,
        epilogue: Epilogue::None,
    };
    let ms = best_ms(reps, || {
        let out = conv(&x, &wt, Some(&b), &attr).unwrap();
        std::hint::black_box(&out);
    });
    let flops = 2.0 * cout as f64 * cin as f64 * (k * k) as f64 * (h * w) as f64;
    println!(
        "conv2d cout={cout:3} cin={cin:3} k={k} x={h}x{w}: {ms:8.3} ms  {:6.1} GFLOP/s",
        flops / (ms / 1000.0) / 1e9
    );
}

fn bench_pool(c: usize, h: usize, w: usize, reps: usize) {
    let mut seed = 0x8765_4321_u64 ^ (c as u64 * 17 + h as u64);
    let x = Tensor::new_f32(vec![1, c, h, w], lcg(&mut seed, c * h * w)).unwrap();
    let attr = PoolAttr {
        kernel_shape: vec![2, 2],
        strides: vec![2, 2],
        pads: vec![0, 0, 0, 0],
    };
    let ms = best_ms(reps, || {
        let out = average_pool(&x, &attr).unwrap();
        std::hint::black_box(&out);
    });
    println!("avgpool c={c:3} x={h}x{w}: {ms:8.4} ms");
}

fn bench_gru(reps: usize) {
    let (seq, batch, input, h) = (64usize, 1usize, 384usize, 256usize);
    let mut seed = 0x2468_ace0_u64;
    let x = Tensor::new_f32(vec![seq, batch, input], lcg(&mut seed, seq * batch * input)).unwrap();
    let wt = Tensor::new_f32(vec![2, 3 * h, input], lcg(&mut seed, 2 * 3 * h * input)).unwrap();
    let rt = Tensor::new_f32(vec![2, 3 * h, h], lcg(&mut seed, 2 * 3 * h * h)).unwrap();
    let bt = Tensor::new_f32(vec![2, 6 * h], lcg(&mut seed, 2 * 6 * h)).unwrap();
    let attr = GruAttr {
        hidden_size: h,
        direction: "bidirectional".to_string(),
        linear_before_reset: true,
        layout: 0,
    };
    let ms = best_ms(reps, || {
        let out = gru(&x, &wt, &rt, &bt, &attr).unwrap();
        std::hint::black_box(&out.y);
    });
    println!("gru seq={seq} batch={batch} input={input} h={h} bidir: {ms:8.3} ms");
}

#[test]
#[ignore = "timing diagnostic for RMVPE CPU kernels"]
fn rmvpe_kernel_bench() {
    let reps = 5;
    let mut overhead_buf = vec![0.0f32; 24 * 8];
    let spawn_ms = best_ms(50, || {
        irvc_cpu::par::par_rows(&mut overhead_buf, 8, |_, row| {
            row[0] = 1.0;
        });
    });
    println!("par_rows scope overhead: {spawn_ms:.4} ms");
    for (cout, cin, h, w, k) in [
        (512, 512, 2, 4, 3),
        (256, 256, 4, 8, 3),
        (128, 128, 8, 16, 3),
        (64, 64, 16, 32, 3),
        (32, 32, 32, 64, 3),
        (16, 16, 64, 128, 3),
        (256, 512, 4, 8, 1),
        (128, 256, 8, 16, 1),
    ] {
        bench_conv(ConvShape { cout, cin, h, w, k }, reps);
    }
    for (c, h, w) in [
        (256, 4, 8),
        (128, 8, 16),
        (64, 16, 32),
        (32, 32, 64),
        (16, 64, 128),
    ] {
        bench_pool(c, h, w, reps);
    }
    bench_gru(reps);
}
