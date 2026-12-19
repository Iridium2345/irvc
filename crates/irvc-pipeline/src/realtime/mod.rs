//! Real-time streaming engine: frame protocol, ring buffer, VAD, stateful
//! effects and the sliding-window scheduler.

pub mod engine;
pub mod frame;
pub mod gate;
pub mod mock;
pub mod net;
pub mod ring;
pub mod state;
pub mod stats;
pub mod stream_fx;
pub mod vad;
pub mod xfade;
