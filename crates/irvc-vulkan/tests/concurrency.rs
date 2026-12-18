//! Concurrency property test: two graphs running on two threads over one
//! [`VulkanBackend`] must overlap their device work, and both must produce the
//! same bits as the single-threaded reference run.
//!
//! Each graph is a chain of small device nodes whose batch ends in one submit
//! and fence wait, so a graph run is dominated by device latency rather than by
//! arithmetic throughput. With one execution context per queue the two threads
//! submit and wait concurrently; a single shared context lock serialises them
//! and leaves the ratio near 1.

mod common;

use std::collections::HashMap;
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use irvc_core::{Error, Tensor};
use irvc_graph::Graph;
use irvc_onnx::ModelProto;
use irvc_vulkan::VulkanBackend;

use common::{attr, feed, model, node};
use irvc_onnx::AttrValue;

/// Graph runs per timed side (amortises process start jitter).
const REPS: usize = 100;
/// Timed rounds per measurement; the best round of each side decides the ratio.
const ROUNDS: usize = 5;
/// Concurrent wall clock must be at most this fraction of the serial sum.
const OVERLAP: f64 = 0.7;
/// Device nodes per graph, all recorded into a single batch.
const LAYERS: usize = 8;

struct Workload {
    graph: Graph,
    feeds: HashMap<String, Tensor>,
}

/// Chain of LeakyRelu over `[1, 16, 64]`: eight device nodes, one batch.
fn chain_model(layers: usize) -> ModelProto {
    let mut nodes = Vec::with_capacity(layers);
    let mut prev = "x".to_string();
    for i in 0..layers {
        let out = format!("h{i}");
        nodes.push(node(
            &format!("act{i}"),
            "LeakyRelu",
            &[&prev],
            &[&out],
            vec![attr("alpha", AttrValue::Float(0.1))],
        ));
        prev = out;
    }
    model(
        nodes,
        vec![],
        &[("x", vec![Some(1), Some(16), Some(64)])],
        &prev,
    )
}

fn workload() -> Result<Workload, Error> {
    let mut feeds = HashMap::new();
    feeds.insert("x".to_string(), feed(&[1, 16, 64]));
    Ok(Workload {
        graph: Graph::from_model(&chain_model(LAYERS), 11)?,
        feeds,
    })
}

fn run_reps(w: &Workload, vk: &VulkanBackend) -> Result<Vec<u32>, Error> {
    let mut last = Vec::new();
    for _ in 0..REPS {
        let out = w.graph.run(&w.feeds, vk)?;
        let y = out
            .values()
            .next()
            .ok_or_else(|| Error::inference("graph returned no output"))?;
        last = y.as_f32()?.iter().map(|v| v.to_bits()).collect();
    }
    Ok(last)
}

/// Run `a` and `b` back to back on the calling thread.
fn serial_ms(a: &Workload, b: &Workload, vk: &VulkanBackend) -> Result<(f64, Vec<u32>), Error> {
    let t = Instant::now();
    let bits_a = run_reps(a, vk)?;
    let bits_b = run_reps(b, vk)?;
    Ok((
        t.elapsed().as_secs_f64() * 1000.0,
        [bits_a, bits_b].concat(),
    ))
}

/// Run `a` and `b` on two threads released together by a barrier.
fn concurrent_ms(a: &Workload, b: &Workload, vk: &VulkanBackend) -> Result<(f64, Vec<u32>), Error> {
    let barrier = Barrier::new(2);
    let started = Instant::now();
    let (bits_a, bits_b) = thread::scope(|s| -> Result<(Vec<u32>, Vec<u32>), Error> {
        let go = &barrier;
        let ta = s.spawn(move || {
            go.wait();
            run_reps(a, vk)
        });
        let tb = s.spawn(move || {
            go.wait();
            run_reps(b, vk)
        });
        let a_bits = ta
            .join()
            .map_err(|_| Error::backend("worker A panicked"))??;
        let b_bits = tb
            .join()
            .map_err(|_| Error::backend("worker B panicked"))??;
        Ok((a_bits, b_bits))
    })?;
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok((ms, [bits_a, bits_b].concat()))
}

#[test]
#[ignore = "timing property: run with --release -- --ignored --nocapture"]
fn two_graphs_on_two_threads_overlap() -> Result<(), Error> {
    let Some(vk) = common::vk() else {
        return Ok(());
    };
    let a = workload()?;
    let b = workload()?;
    // Warm up: create the pipeline, upload the feed, settle the buffer pool.
    let (warm_ms, ref_bits) = serial_ms(&a, &b, &vk)?;
    let mut serial = f64::INFINITY;
    let mut concurrent = f64::INFINITY;
    for _ in 0..ROUNDS {
        serial = serial.min(serial_ms(&a, &b, &vk)?.0);
        let (ms, got_bits) = concurrent_ms(&a, &b, &vk)?;
        concurrent = concurrent.min(ms);
        assert_eq!(got_bits, ref_bits, "output drifted under concurrency");
    }
    eprintln!(
        "warm={warm_ms:.2}ms serial={serial:.2}ms concurrent={concurrent:.2}ms ratio={:.3}",
        concurrent / serial
    );
    assert!(
        concurrent < OVERLAP * serial,
        "device work did not overlap: concurrent {concurrent:.2} ms vs serial {serial:.2} ms"
    );
    Ok(())
}
