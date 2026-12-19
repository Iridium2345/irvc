//! Streaming post-effect state tests: chunked processing matches whole apply.

use irvc_pipeline::post_fx::{self, Compressor, Delay, Limiter, Lowpass, PostFx, Reverb};
use irvc_pipeline::realtime::stream_fx::StreamFx;

fn signal(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = i as f32;
            0.6 * (x * 0.05).sin() + 0.1 * (x * 0.31).cos()
        })
        .collect()
}

fn full_fx() -> PostFx {
    PostFx {
        reverb: Some(Reverb::default()),
        limiter: Some(Limiter::default()),
        gain_db: Some(-3.0),
        compressor: Some(Compressor::default()),
        delay: Some(Delay::default()),
        lowpass: Some(Lowpass::default()),
    }
}

#[test]
fn chunked_stream_matches_whole_apply() {
    let sr = 40000;
    let fx = full_fx();
    let input = signal(4000);
    let mut whole = input.clone();
    post_fx::apply(&mut whole, sr, &fx);
    let mut stream = StreamFx::new(&fx, sr);
    let mut got = Vec::with_capacity(input.len());
    for chunk in input.chunks(700) {
        let mut c = chunk.to_vec();
        stream.process(&mut c);
        got.extend_from_slice(&c);
    }
    assert_eq!(got.len(), whole.len());
    for (i, (a, b)) in got.iter().zip(&whole).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6,
            "sample {i}: streamed {a} vs whole {b}"
        );
    }
}

#[test]
fn disabled_fx_is_identity() {
    let mut x = signal(512);
    let orig = x.clone();
    let mut stream = StreamFx::new(&PostFx::default(), 8000);
    stream.process(&mut x);
    assert_eq!(x, orig);
}

#[test]
fn delay_state_carries_across_chunks() {
    let sr = 1000;
    let fx = PostFx {
        delay: Some(Delay {
            delay_seconds: 0.004,
            feedback: 0.0,
            mix: 1.0,
        }),
        ..PostFx::default()
    };
    let mut stream = StreamFx::new(&fx, sr);
    let mut a = vec![1.0, 0.0, 0.0, 0.0];
    let mut b = vec![0.0, 0.0, 0.0, 0.0];
    stream.process(&mut a);
    stream.process(&mut b);
    // Delay length is 4 samples: the impulse must appear in the next chunk.
    assert_eq!(a, vec![0.0, 0.0, 0.0, 0.0]);
    assert_eq!(b, vec![1.0, 0.0, 0.0, 0.0]);
}
