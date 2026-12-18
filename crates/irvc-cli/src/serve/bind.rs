//! Backend resolution and selection helpers for `serve`.

use std::path::PathBuf;

use irvc_core::{Error, Result};
use irvc_cpu::CpuBackend;
use irvc_pipeline::pipeline::StageBackends;
use irvc_vulkan::VulkanBackend;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Choice {
    Cpu,
    Vulkan,
    Hybrid,
    Auto,
}

impl Choice {
    pub(super) fn parse(s: &str) -> Result<Self> {
        match s {
            "cpu" => Ok(Self::Cpu),
            "vulkan" => Ok(Self::Vulkan),
            "hybrid" => Ok(Self::Hybrid),
            "auto" => Ok(Self::Auto),
            other => Err(Error::params(format!("unknown backend `{other}`"))),
        }
    }
}

pub(super) fn name(c: Choice) -> &'static str {
    match c {
        Choice::Cpu => "cpu",
        Choice::Vulkan => "vulkan",
        Choice::Hybrid => "hybrid",
        Choice::Auto => "auto",
    }
}

pub(super) fn parse_u64(s: &str, key: &str) -> Result<u64> {
    s.parse()
        .map_err(|_| Error::params(format!("bad value for {key}: {s}")))
}

pub(super) fn env_dir(env: &str, fallback: &str) -> PathBuf {
    std::env::var(env)
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(fallback))
}

/// Open the Vulkan backend when the choice needs it.
pub(super) fn open_vk(choice: Choice) -> Result<Option<VulkanBackend>> {
    match choice {
        Choice::Cpu => Ok(None),
        Choice::Vulkan | Choice::Hybrid => Ok(Some(VulkanBackend::new()?)),
        Choice::Auto => match VulkanBackend::new() {
            Ok(v) => {
                eprintln!(
                    "auto: selecting hybrid backend on vulkan device `{}`",
                    v.device_name()?
                );
                Ok(Some(v))
            }
            Err(e) => {
                eprintln!("auto: vulkan unavailable ({e}); selecting cpu");
                Ok(None)
            }
        },
    }
}

/// Per-stage backend bindings for the resolved choice.
pub(super) fn stage_backends<'a>(
    choice: Choice,
    cpu: &'a CpuBackend,
    vk: &'a Option<VulkanBackend>,
) -> StageBackends<'a> {
    match (choice, vk) {
        (Choice::Vulkan, Some(v)) => StageBackends {
            features: v,
            f0: v,
            generator: v,
        },
        (Choice::Hybrid, Some(v)) => StageBackends {
            features: cpu,
            f0: cpu,
            generator: v,
        },
        _ => StageBackends {
            features: cpu,
            f0: cpu,
            generator: cpu,
        },
    }
}
