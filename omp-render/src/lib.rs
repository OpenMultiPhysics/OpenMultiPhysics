//! GPU rendering of results: world-space render scene, compute path tracer (BVH traversal, optional hardware ray
//! queries), GPU geometry (mesh shaders with a compute fallback), volumes, denoising and offline export.
//!
//! Every hardware feature is optional: the renderer detects the adapter's capabilities at run time and falls back to
//! compute shaders, then to the CPU raster of the 3D viewer.

pub mod accel;
pub mod baseline;
pub mod camera_path;
pub mod cpu_raster;
pub mod denoise;
pub mod device;
pub mod env;
pub mod export;
pub mod geom;
pub mod gif;
pub mod gpu_caps;
pub mod hud;
pub mod live;
pub mod oidn;
pub mod pde_gpu;
pub mod preview;
pub mod project;
pub mod pt;
pub mod pt_check;
pub mod pt_rq;
pub mod pt_scene;
pub mod raster;
pub mod scene;
pub mod spectral;
pub mod sph_gpu;
pub mod spike;
pub mod util;
pub mod volume;

fn probe_wgpu_adapter() -> (Option<String>, Option<u64>) {
    let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }));
    let Ok(adapter) = adapter else {
        return (None, None);
    };
    let info = adapter.get_info();
    let name = (!info.name.trim().is_empty()).then_some(info.name.clone());
    if info.device_type == wgpu::DeviceType::Cpu {
        return (name.map(|n| format!("{n} (software)")), None);
    }
    let limits = adapter.limits();
    let vram = (limits.max_buffer_size > 0).then_some(limits.max_buffer_size);
    (name, vram)
}

/// Registers native `wgpu` GPU backends (`pde_gpu`, `sph_gpu`, `preflight`) with `omp-core`.
pub fn register() {
    pde_gpu::register();
    sph_gpu::register();
    omp_core::preflight::register_gpu_probe(probe_wgpu_adapter);
}
