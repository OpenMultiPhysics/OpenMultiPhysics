//! Optional cross-vendor (`wgpu` Metal / Vulkan / DX12) GPU compute accelerator for DFSPH
//! iterative pressure and divergence-free solves.
//!
//! The `wgpu` implementation lives in `omp-render::sph_gpu` and registers itself via
//! [`register_backend`], keeping `omp-core` (and `omp-fmu`) free of `wgpu` and GPU shaders.

use std::any::Any;
use std::sync::OnceLock;

/// Default minimum fluid particle count to engage automatic GPU DFSPH offload.
pub const GPU_MIN_PARTICLES: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuPref {
    Disabled,
    Auto,
    Force,
}

fn gpu_pref() -> GpuPref {
    match std::env::var("OMP_SPH_GPU").ok().as_deref().map(str::trim) {
        Some("0" | "false" | "off" | "no") => GpuPref::Disabled,
        Some("1" | "true" | "on" | "yes" | "force") => GpuPref::Force,
        Some(s) if !s.is_empty() => GpuPref::Auto,
        _ => match crate::exec::hardware_settings().sph_gpu {
            crate::exec::SphGpuMode::Disabled => GpuPref::Disabled,
            crate::exec::SphGpuMode::Force => GpuPref::Force,
            crate::exec::SphGpuMode::Auto => GpuPref::Auto,
        },
    }
}

/// Type-erased persistent GPU scratch buffers owned by [`crate::sph::solver::SphSolver`].
pub struct SphGpuWork {
    inner: Box<dyn Any + Send>,
}

impl SphGpuWork {
    pub fn new<T: Any + Send + 'static>(v: T) -> Self {
        Self { inner: Box::new(v) }
    }
    pub fn downcast<T: Any + Send + 'static>(self) -> Result<T, Self> {
        match self.inner.downcast::<T>() {
            Ok(v) => Ok(*v),
            Err(inner) => Err(Self { inner }),
        }
    }
}

/// Input views for uploading the static per-substep DFSPH CSR graph to GPU.
pub struct DfsphGpuInput<'a> {
    pub nf: usize,
    pub nb: usize,
    pub fnbr_off: &'a [u32],
    pub fnbr_j: &'a [u32],
    pub fnbr_mgw_x: &'a [f32],
    pub fnbr_mgw_y: &'a [f32],
    pub fnbr_mgw_z: &'a [f32],
    pub bnbr_off: &'a [u32],
    pub bnbr_jb: &'a [u32],
    pub bnbr_pgw_x: &'a [f32],
    pub bnbr_pgw_y: &'a [f32],
    pub bnbr_pgw_z: &'a [f32],
    pub wet_b_list: &'a [u32],
    pub adami_off: &'a [u32],
    pub adami_i: &'a [u32],
    pub adami_wnorm: &'a [f32],
    pub sb_vec: &'a [[f64; 3]],
    pub cb_val: &'a [f64],
    pub pos: &'a [[f64; 3]],
    pub b_pos: &'a [[f64; 3]],
    pub rho: &'a [f64],
    pub alpha: &'a [f64],
    pub normal_in: &'a [[f64; 3]],
    pub has_st: bool,
    pub h: f64,
    pub gravity: [f64; 3],
    pub rho_tgt: f64,
    /// Inverse lattice reference density `1 / rho_ref` used for boundary `b_kappa / rho_ref`
    /// so fluid-boundary pressure terms match interior fluid-fluid `kappa_i / rho_i` exactly.
    pub inv_rho_ref: f64,
    pub dt: f64,
    /// Warm-start multiplier `(dt_prev / dt).clamp(0.25, 1.5) * 0.75` (`0.0` to disable).
    pub warm_scale: f64,
    pub tol: f64,
    pub max_guard: f64,
    pub min_sup: usize,
    pub max_iters: usize,
}

/// Native `wgpu` DFSPH backend registered by `omp-render::sph_gpu`.
pub struct SphGpuBackend {
    pub available: fn() -> bool,
    pub device_name: fn() -> Option<String>,
    pub solve_density:
        fn(&mut Option<SphGpuWork>, &DfsphGpuInput<'_>, &mut [[f64; 3]], &mut [f64], &mut [f64]) -> Result<(), String>,
    pub solve_divergence:
        fn(&mut Option<SphGpuWork>, &DfsphGpuInput<'_>, &mut [[f64; 3]], &mut [f64]) -> Result<(), String>,
}

static BACKEND: OnceLock<SphGpuBackend> = OnceLock::new();

pub fn register_backend(backend: SphGpuBackend) {
    let _ = BACKEND.set(backend);
}

/// Returns `true` when GPU DFSPH offload should be attempted for `nf` fluid particles.
#[inline]
pub fn should_use_gpu(nf: usize) -> bool {
    let Some(b) = BACKEND.get() else { return false };
    match gpu_pref() {
        GpuPref::Disabled => false,
        GpuPref::Force => nf > 0 && (b.available)(),
        GpuPref::Auto => nf >= GPU_MIN_PARTICLES && (b.available)(),
    }
}

/// Returns `true` if a usable `wgpu` compute adapter is available for SPH.
pub fn gpu_available() -> bool {
    let Some(b) = BACKEND.get() else { return false };
    gpu_pref() != GpuPref::Disabled && (b.available)()
}

/// Human-readable adapter name when a GPU compute device is active.
pub fn gpu_device_name() -> Option<String> {
    let b = BACKEND.get()?;
    if gpu_pref() == GpuPref::Disabled {
        return None;
    }
    (b.device_name)()
}

pub fn solve_dfsph_density_gpu(
    work: &mut Option<SphGpuWork>,
    inp: &DfsphGpuInput<'_>,
    vel: &mut [[f64; 3]],
    kr: &mut [f64],
    b_kappa: &mut [f64],
) -> Result<(), String> {
    let b = BACKEND.get().ok_or_else(|| "GPU SPH backend not registered".to_string())?;
    (b.solve_density)(work, inp, vel, kr, b_kappa)
}

pub fn solve_dfsph_divergence_gpu(
    work: &mut Option<SphGpuWork>,
    inp: &DfsphGpuInput<'_>,
    vel: &mut [[f64; 3]],
    kv: &mut [f64],
) -> Result<(), String> {
    let b = BACKEND.get().ok_or_else(|| "GPU SPH backend not registered".to_string())?;
    (b.solve_divergence)(work, inp, vel, kv)
}
