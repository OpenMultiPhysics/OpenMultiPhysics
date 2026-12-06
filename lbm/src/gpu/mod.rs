//! GPU runtime abstraction, device discovery, client initialization, and host staging.

pub mod devices;
pub mod memory;
pub mod runtime;
pub mod staging;

use std::fmt;

/// Compute runtime powering a CubeCL device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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

/// Graphics/compute backend reported in `DEVICES` (`lbm/PROTOCOL.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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

/// Selected storage path for `FP16S` (`docs/design/lbm_engine.md` §7.4).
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

/// Hardware/adapter capability flags and resource bounds relevant to LBM dispatch.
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
        if self.shader_f16 {
            Fp16sPath::NativeF16
        } else {
            Fp16sPath::Fp32Fallback
        }
    }
}
