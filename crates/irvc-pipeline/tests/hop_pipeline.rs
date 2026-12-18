//! Hop pipeline red tests: front/generator overlap and bitwise serial parity.

mod hop_common;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use hop_common::{HOP_SR, Probe, State, load_pipe, models_ok, window};
use irvc_backend::BackendKind;
use irvc_core::Result;
use irvc_cpu::CpuBackend;
use irvc_pipeline::pipeline::{HopPipeline, StageBackends};

fn serial_runs(hp: &HopPipeline<'_>, windows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let cpu = CpuBackend;
    let plain = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    let mut serial: Vec<Vec<f32>> = Vec::new();
    for w in windows {
        let r = hp.run(&plain, HOP_SR, std::slice::from_ref(w))?;
        serial.extend(r.audio);
    }
    Ok(serial)
}

fn pipelined_run(hp: &HopPipeline<'_>, windows: &[Vec<f32>]) -> Result<(Vec<Vec<f32>>, bool)> {
    let cpu = CpuBackend;
    let st = Arc::new(State::default());
    let probe_front = Probe {
        inner: &cpu,
        st: st.clone(),
        is_gen: false,
        kind: BackendKind::Cpu,
    };
    let probe_gen = Probe {
        inner: &cpu,
        st: st.clone(),
        is_gen: true,
        kind: BackendKind::Cpu,
    };
    let backends = StageBackends {
        features: &probe_front,
        f0: &probe_front,
        generator: &probe_gen,
    };
    let run = hp.run(&backends, HOP_SR, windows)?;
    Ok((run.audio, st.overlap.load(Ordering::Relaxed)))
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn hop_pipeline_propagates_stage_error() -> Result<()> {
    if !models_ok() {
        return Ok(());
    }
    let pipe = load_pipe()?;
    let hp = HopPipeline::new(&pipe);
    let cpu = CpuBackend;
    let backends = StageBackends {
        features: &cpu,
        f0: &cpu,
        generator: &cpu,
    };
    // A window too short to produce a single frame must fail the whole run
    // and yield no partial audio.
    let windows = vec![vec![0.0f32; 8]];
    let r = hp.run(&backends, HOP_SR, &windows);
    assert!(r.is_err(), "short hop window must return an error");
    Ok(())
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn hop_pipeline_overlaps_and_matches_serial() -> Result<()> {
    if !models_ok() {
        return Ok(());
    }
    let pipe = load_pipe()?;
    let hp = HopPipeline::new(&pipe);
    let windows = vec![window(0.0), window(0.7)];
    let serial = serial_runs(&hp, &windows)?;
    let (pipelined, overlap) = pipelined_run(&hp, &windows)?;
    assert_eq!(pipelined.len(), serial.len(), "one audio buffer per hop");
    for (i, (a, b)) in pipelined.iter().zip(serial.iter()).enumerate() {
        assert_eq!(a.len(), b.len(), "hop {i} audio length");
        let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same, "hop {i} audio differs from the serial run");
    }
    assert!(
        overlap,
        "front of hop k+1 must run while generator of hop k runs"
    );
    eprintln!(
        "hop pipeline: overlap observed, {} hops bitwise equal",
        pipelined.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires models and golden fixtures"]
fn hop_front_stages_serialize_when_both_vulkan() -> Result<()> {
    if !models_ok() {
        return Ok(());
    }
    let pipe = load_pipe()?;
    let hp = HopPipeline::new(&pipe);
    let cpu = CpuBackend;
    let st = Arc::new(State::default());
    // CPU kernels behind a Vulkan label: the front stages must not run
    // concurrently when both name the Vulkan device.
    let probe_front = Probe {
        inner: &cpu,
        st: st.clone(),
        is_gen: false,
        kind: BackendKind::Vulkan,
    };
    let probe_gen = Probe {
        inner: &cpu,
        st: st.clone(),
        is_gen: true,
        kind: BackendKind::Cpu,
    };
    let backends = StageBackends {
        features: &probe_front,
        f0: &probe_front,
        generator: &probe_gen,
    };
    let windows = vec![window(0.0)];
    hp.run(&backends, HOP_SR, &windows)?;
    assert!(
        !st.front_overlap.load(Ordering::Relaxed),
        "two Vulkan front stages must not run concurrently"
    );
    Ok(())
}
