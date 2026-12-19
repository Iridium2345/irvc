//! Realtime TCP client for `irvc-v2 serve`: captures audio (PulseAudio on
//! Linux, or a WAV file), streams framed audio to the server and plays the
//! converted audio back (PulseAudio sink or WAV file).

pub mod audio;
pub mod cli;
pub mod link;
pub mod queue;
pub mod resample_blocks;
pub mod run;
