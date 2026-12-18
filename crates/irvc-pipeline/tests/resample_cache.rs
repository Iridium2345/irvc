//! Resample phase-table contract tests: bitwise parity with the direct formula.

use std::collections::HashSet;
use std::sync::{Mutex, MutexGuard};

use irvc_pipeline::pipeline::clear_caches;
use irvc_pipeline::resample;

/// The resample table cache is process-global; tests that inspect it must not
/// run alongside each other.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const HALF_WIDTH_BASE: usize = 32;
const KAISER_BETA: f64 = 10.0;
const CUTOFF_SCALE: f64 = 0.96;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half = x / 2.0;
    for k in 1..=25 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Direct transcription of the original per-sample formula.
fn direct_resample(input: &[f32], in_sr: u32, out_sr: u32) -> Vec<f32> {
    if in_sr == out_sr {
        return input.to_vec();
    }
    if input.is_empty() {
        return Vec::new();
    }
    let ratio = out_sr as f64 / in_sr as f64;
    let scale = if ratio < 1.0 { 1.0 / ratio } else { 1.0 };
    let half = ((HALF_WIDTH_BASE as f64) * scale).ceil() as usize;
    let fc = 0.5 * ratio.min(1.0) * CUTOFF_SCALE;
    let n_out = ((input.len() as f64) * (out_sr as f64) / (in_sr as f64)).round() as usize;
    let n_in = input.len();
    let norm = bessel_i0(KAISER_BETA);
    let mut window = vec![0.0f64; 2 * half + 1];
    for (k, w) in window.iter_mut().enumerate() {
        let x = (k as f64 - half as f64) / half as f64;
        let arg = (1.0 - x * x).max(0.0).sqrt();
        *w = bessel_i0(KAISER_BETA * arg) / norm;
    }
    let mut out = Vec::with_capacity(n_out);
    let mut weights = vec![0.0f64; 2 * half + 1];
    for n in 0..n_out {
        let t = n as f64 / ratio;
        let center = t.floor() as isize;
        let frac = t - center as f64;
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for (j, wj) in weights.iter_mut().enumerate() {
            let k = j as isize - half as isize;
            let idx = center + k;
            let w = window[j] * 2.0 * fc * sinc(2.0 * fc * (k as f64 - frac));
            *wj = w;
            let i = idx.clamp(0, n_in as isize - 1) as usize;
            sum += input[i] as f64 * w;
            wsum += w;
        }
        out.push((sum / wsum) as f32);
    }
    out
}

fn signal(len: usize) -> Vec<f32> {
    (0..len)
        .map(|k| ((k as f32) * 0.0031).sin() * 0.4 + ((k as f32) * 0.07).cos() * 0.01)
        .collect()
}

#[test]
fn phase_table_bitwise_matches_direct() {
    let _g = serial();
    for (in_sr, out_sr, len) in [
        (16000u32, 40000u32, 5280usize),
        (40000, 16000, 13200),
        (48000, 40000, 96000),
        (48000, 16000, 48000),
        (44100, 40000, 44100),
    ] {
        let input = signal(len);
        let got = resample::resample(&input, in_sr, out_sr).expect("resample");
        let want = direct_resample(&input, in_sr, out_sr);
        assert_eq!(got.len(), want.len(), "{in_sr}->{out_sr} len");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{in_sr}->{out_sr} sample {i}: got {g} want {w}"
            );
        }
    }
}

#[test]
fn table_rows_do_not_grow_after_repeat() {
    let _g = serial();
    let input = signal(5280);
    let _ = resample::resample(&input, 16000, 40000).expect("first");
    let before = resample::cached_phase_rows(16000, 40000).expect("pair cached");
    assert!(before > 0, "first call must populate rows");
    let _ = resample::resample(&input, 16000, 40000).expect("second");
    let after = resample::cached_phase_rows(16000, 40000).expect("pair cached");
    assert_eq!(before, after, "repeated call must not add rows");
}

#[test]
fn phase_table_rows_are_bounded() {
    let _g = serial();
    // 11025->40000 produces far more than 4096 distinct fractional phases on
    // a 40000-sample input; the row cache must evict oldest rows instead of
    // growing without bound.
    let input = signal(40000);
    let _ = resample::resample(&input, 11025, 40000).expect("resample");
    let rows = resample::cached_phase_rows(11025, 40000).expect("pair cached");
    assert!(rows > 0, "resample must populate rows");
    assert!(
        rows <= resample::MAX_PHASE_ROWS,
        "row cache must stay bounded, got {rows}"
    );
}

#[test]
fn lru_keeps_reused_phases_built_once() {
    let _g = serial();
    clear_caches();
    // 11025->40000 spreads its phases over more distinct values than the row
    // cap, so a long call must evict rows it is still using. Recurring phases
    // stay hot under LRU and are built exactly once; FIFO drops them and
    // rebuilds them later in the same call.
    let input = signal(40000);
    let _ = resample::resample(&input, 11025, 40000).expect("resample");
    let ratio = 40000.0f64 / 11025.0f64;
    let n_out = resample::output_len(input.len(), 11025, 40000);
    let mut distinct: HashSet<u64> = HashSet::new();
    for n in 0..n_out {
        let t = n as f64 / ratio;
        distinct.insert((t - t.floor()).to_bits());
    }
    assert!(
        distinct.len() > resample::MAX_PHASE_ROWS,
        "test input must exceed the row cap, got {} distinct phases",
        distinct.len()
    );
    let builds = resample::cached_phase_builds(11025, 40000).expect("pair cached");
    assert_eq!(
        builds,
        distinct.len(),
        "each distinct phase must be built once under LRU"
    );
}

#[test]
fn phase_table_pairs_are_bounded() {
    let _g = serial();
    let input = signal(4000);
    for i in 0..40u32 {
        let in_sr = 8000 + i * 1000;
        let _ = resample::resample(&input, in_sr, 48000).expect("resample");
    }
    let pairs = resample::cached_pair_count();
    assert!(pairs <= 8, "pair cache must stay bounded, got {pairs}");
}
