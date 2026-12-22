//! Shared CubeCL `0.11.4` GPU runtime discovery, client initialization, VRAM queries,
//! persistent kernel cache configuration, and host staging helpers.
//!
//! Used by `lbm`, `mpm` (with `gpu` feature), and `vbd` (with `gpu` feature) so that
//! multi-call binaries such as `omp-gpu` share a single `INITIALIZED_WGPU` registration
//! table and a single `CACHE_INIT` guard across all GPU solvers.
//!
//! Feature flags:
//! - `wgpu`: enables `cubecl/wgpu`, `wgpu`, `wgpu-hal`, `pollster`, and Apple Metal VRAM probing.
//! - `cuda`: enables `cubecl/cuda` and dynamic `cudarc` driver detection on non-macOS hosts.
//! - `f16`: enables `half::f16` capability refinement via CubeCL `Client::properties()`.
//! - `serde`: derives `Serialize` / `Deserialize` on [`RuntimeKind`] and [`BackendKind`].
//!
//! With default features (empty), this crate compiles with zero GPU dependencies.

use std::fmt;

#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub mod client;
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub mod devices;
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub mod runtime;
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub mod staging;

/// Compute runtime powering a CubeCL device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
pub enum RuntimeKind {
    Wgpu,
    Cuda,
}

impl RuntimeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wgpu => "wgpu",
            Self::Cuda => "cuda",
        }
    }
}

impl fmt::Display for RuntimeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Graphics/compute backend reported for an enumerated compute device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
pub enum BackendKind {
    Cuda,
    Metal,
    Vulkan,
    Dx12,
    Gl,
    Cpu,
    Other,
}

impl BackendKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Dx12 => "dx12",
            Self::Gl => "gl",
            Self::Cpu => "cpu",
            Self::Other => "other",
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Selected 16-bit storage path based on adapter `SHADER_F16` support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fp16sPath {
    /// Native 16-bit `Array<f16>` storage without RMW tearing.
    NativeF16,
    /// Transparent upgrade to `FP32` when `SHADER_F16` is unavailable.
    Fp32Fallback,
}

impl Fp16sPath {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeF16 => "native-f16",
            Self::Fp32Fallback => "fp32-fallback",
        }
    }
}

impl fmt::Display for Fp16sPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Hardware/adapter capability flags and resource bounds relevant to GPU solver dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub shader_f16: bool,
    pub shader_float32_atomic: bool,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_workgroups_per_dim: u32,
}

impl DeviceCapabilities {
    /// Selects native `f16` storage when `SHADER_F16` is supported, or `FP32` fallback otherwise.
    pub const fn fp16s_path(&self) -> Fp16sPath {
        if self.shader_f16 { Fp16sPath::NativeF16 } else { Fp16sPath::Fp32Fallback }
    }
}

#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub use client::{init_client, refine_capabilities};
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub use devices::{
    DeviceInfo, device_rank_key, enumerate_devices, parse_sysfs_hex_u32, parse_sysfs_u64, select_best_device,
    select_best_device_from, select_best_device_index, select_best_device_index_with_warning, select_device,
    select_dx12_vram_bytes, select_vulkan_vram_bytes, vram_fallback_from_limit_mb,
};
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub use runtime::{available_runtimes, cuda_available, init_cubecl_cache, resolve_cubecl_cache_dir_from};
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub use staging::HostStaging;
