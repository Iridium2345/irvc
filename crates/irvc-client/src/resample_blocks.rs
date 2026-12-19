//! Client-side resampling: device rate (48 kHz default) <-> model rate
//! (40 kHz), plus the block geometry shared by capture and playback.

use irvc_core::{Error, Result};
use irvc_pipeline::resample;

/// Default device block length in ms (PulseAudio `pa_simple_read/write` call).
pub const DEFAULT_DEV_BLOCK_MS: u32 = 20;

/// Block geometry at the device and model rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockPlan {
    dev_rate: u32,
    model_rate: u32,
    block_ms: u32,
    dev_block_ms: u32,
}

impl BlockPlan {
    /// Plan with the default device block length.
    pub fn new(dev_rate: u32, model_rate: u32, block_ms: u32) -> Result<Self> {
        Self::with_dev_block(dev_rate, model_rate, block_ms, DEFAULT_DEV_BLOCK_MS)
    }

    /// Plan with an explicit device block length; all sizes must be > 0.
    pub fn with_dev_block(
        dev_rate: u32,
        model_rate: u32,
        block_ms: u32,
        dev_block_ms: u32,
    ) -> Result<Self> {
        if dev_rate == 0 || model_rate == 0 || block_ms == 0 || dev_block_ms == 0 {
            return Err(Error::params(
                "block plan: rates and block lengths must be > 0",
            ));
        }
        Ok(Self {
            dev_rate,
            model_rate,
            block_ms,
            dev_block_ms,
        })
    }

    /// Samples per device read/write block.
    pub fn dev_block(&self) -> usize {
        (self.dev_rate as u64 * self.dev_block_ms as u64 / 1000).max(1) as usize
    }

    /// Samples per model block sent to the server.
    pub fn model_block(&self) -> usize {
        (self.model_rate as u64 * self.block_ms as u64 / 1000).max(1) as usize
    }

    /// Device samples consumed by one model block.
    pub fn dev_per_model_block(&self) -> usize {
        (self.dev_rate as u64 * self.block_ms as u64 / 1000).max(1) as usize
    }

    pub fn dev_rate(&self) -> u32 {
        self.dev_rate
    }

    pub fn model_rate(&self) -> u32 {
        self.model_rate
    }

    pub fn dev_block_ms(&self) -> u32 {
        self.dev_block_ms
    }
}

/// Resample a device-rate block to the model rate (`identity` when equal).
pub fn to_model(x: &[f32], dev_rate: u32, model_rate: u32) -> Result<Vec<f32>> {
    if dev_rate == model_rate {
        Ok(x.to_vec())
    } else {
        resample::resample(x, dev_rate, model_rate)
    }
}

/// Resample a model-rate block back to the device rate (`identity` when equal).
pub fn to_device(x: &[f32], model_rate: u32, dev_rate: u32) -> Result<Vec<f32>> {
    if model_rate == dev_rate {
        Ok(x.to_vec())
    } else {
        resample::resample(x, model_rate, dev_rate)
    }
}
