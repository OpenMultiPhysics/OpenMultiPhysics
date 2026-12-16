//! Device selection, precision and size-threshold policy of the GPU linear algebra path.
//!
//! Everything here is plain Rust (no `wgpu`), so it compiles on every target and is unit-testable without an
//! adapter.

use std::fmt;

/// Where a linear solve may run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// Always the CPU solvers.
    #[default]
    Cpu,
    /// The GPU whenever an adapter exists and the method is supported (Jacobi / unpreconditioned CG or BiCGStab on a
    /// real matrix); the CPU otherwise. Never an error: absence of a GPU falls back silently.
    Gpu,
    /// Like [`Device::Gpu`], but only for systems with at least [`auto_min_nnz`] stored entries, below which the
    /// CPU is faster (launch and transfer latency).
    Auto,
}

impl Device {
    /// Parses `cpu`, `gpu` or `auto` (case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Some(Device::Cpu),
            "gpu" => Some(Device::Gpu),
            "auto" => Some(Device::Auto),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Gpu => "gpu",
            Device::Auto => "auto",
        }
    }
}

/// Arithmetic of the GPU kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// `f64` when the adapter supports `SHADER_F64` (Vulkan on most discrete GPUs), otherwise `f32` with iterative
    /// refinement. Overridable with `OMP_PDE_GPU_PRECISION=f32|f64|auto`.
    #[default]
    Auto,
    /// Single precision inside the kernels; the solver wraps them in an `f64` iterative-refinement loop (true
    /// residual and solution update on the CPU), so the solution still meets the requested tolerance.
    F32,
    /// Native double precision; an error when the adapter does not support it.
    F64,
}

impl Precision {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Precision::Auto),
            "f32" | "single" | "fp32" => Some(Precision::F32),
            "f64" | "double" | "fp64" => Some(Precision::F64),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Precision::Auto => "auto",
            Precision::F32 => "f32",
            Precision::F64 => "f64",
        }
    }
}

/// Resolves a requested precision against what the adapter supports: `Auto` becomes `F64` or `F32`, an explicit
/// `F64` without `SHADER_F64` is an error. The result is never `Auto`.
pub fn resolve_precision(requested: Precision, adapter_has_f64: bool) -> Result<Precision, GpuError> {
    match requested {
        Precision::Auto => Ok(if adapter_has_f64 { Precision::F64 } else { Precision::F32 }),
        Precision::F32 => Ok(Precision::F32),
        Precision::F64 if adapter_has_f64 => Ok(Precision::F64),
        Precision::F64 => Err(GpuError::Unsupported(
            "the adapter has no SHADER_F64 (Metal and DirectX 12 never have it); use f32 with iterative refinement"
                .into(),
        )),
    }
}

/// GPU Krylov method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuKrylov {
    /// Conjugate gradients, symmetric positive definite.
    Cg,
    /// BiCGStab, general nonsingular.
    BiCgStab,
}

impl GpuKrylov {
    pub fn label(self) -> &'static str {
        match self {
            GpuKrylov::Cg => "cg",
            GpuKrylov::BiCgStab => "bicgstab",
        }
    }
}

/// Smallest number of stored entries from which [`Device::Auto`] uses the GPU.
///
/// Rationale (estimate, to be calibrated on the target machines): one CG iteration is 6 dispatches and
/// BiCGStab 10, about 10-20 us each of launch latency, and the scalars are read back once per batch. A CPU CG
/// iteration (rayon SpMV, 3 dots, 3 axpys) costs about 12 bytes per stored entry plus 10 vectors of 8 bytes per
/// row at 20-40 GB/s, i.e. roughly 0.15 ms at 2e5 entries and 0.7 ms at 1e6. The crossover is therefore near
/// 3e5-5e5 entries (about 5e4 rows of a 2D five-point stencil).
pub const AUTO_MIN_NNZ: usize = 400_000;

/// [`AUTO_MIN_NNZ`], or the value of `OMP_PDE_GPU_MIN_NNZ` when set to a number.
pub fn auto_min_nnz() -> usize {
    min_nnz_from(std::env::var("OMP_PDE_GPU_MIN_NNZ").ok().as_deref())
}

/// The threshold for an optional override string.
pub fn min_nnz_from(var: Option<&str>) -> usize {
    var.and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(AUTO_MIN_NNZ)
}

/// Whether a system with `nrows` rows and `nnz` stored entries should go to the GPU under `device`.
pub fn wants_gpu(device: Device, nrows: usize, nnz: usize, min_nnz: usize) -> bool {
    match device {
        Device::Cpu => false,
        Device::Gpu => nrows > 0,
        Device::Auto => nnz >= min_nnz,
    }
}

/// `true` when `OMP_PDE_GPU` is set to `0`, `off`, `false` or `no` (the GPU path is disabled globally).
pub fn disabled_by_env() -> bool {
    disabled_value(std::env::var("OMP_PDE_GPU").ok().as_deref())
}

/// The override string of [`disabled_by_env`].
pub fn disabled_value(var: Option<&str>) -> bool {
    matches!(var.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false" | "no"))
}

/// Why the GPU path is not available or a GPU operation failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    /// Switched off with `OMP_PDE_GPU=0`.
    Disabled,
    /// No usable adapter (headless machine, no driver, or only a software rasterizer).
    NoAdapter(String),
    /// The adapter or the matrix cannot do what was asked (no `SHADER_F64`, non-square matrix, ...).
    Unsupported(String),
    /// The system does not fit the device limits (buffer size, dispatch size).
    TooLarge(String),
    /// A wgpu failure (device creation, shader compilation, validation, mapping).
    Device(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Disabled => write!(f, "GPU linear algebra disabled by OMP_PDE_GPU"),
            GpuError::NoAdapter(m) => write!(f, "no GPU adapter: {m}"),
            GpuError::Unsupported(m) => write!(f, "GPU path unsupported: {m}"),
            GpuError::TooLarge(m) => write!(f, "system too large for the GPU: {m}"),
            GpuError::Device(m) => write!(f, "GPU error: {m}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// The adapter the GPU path runs on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    /// `Vulkan`, `Metal`, `Dx12`, `Gl`, ...
    pub backend: String,
    /// `DiscreteGpu`, `IntegratedGpu`, `VirtualGpu`, `Cpu`, `Other`.
    pub device_type: String,
    /// The device was created with `SHADER_F64`.
    pub has_f64: bool,
    /// Largest storage-buffer binding [bytes].
    pub max_binding_bytes: u64,
}
