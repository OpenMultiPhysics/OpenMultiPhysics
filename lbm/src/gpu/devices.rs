//! Cross-runtime device enumeration without allocating lattice buffers.

use std::collections::HashMap;

use cubecl::wgpu::{WgpuBackend, WgpuDeviceKind};

use super::{BackendKind, DeviceCapabilities, RuntimeKind};

/// Descriptor for an enumerated compute device across `cuda` and `wgpu`.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Global protocol device id (`0..N-1`), CUDA devices first.
    pub id: usize,
    pub runtime: RuntimeKind,
    pub backend: BackendKind,
    /// Per-runtime device ordinal (CUDA ordinal or enumeration index within wgpu).
    pub runtime_index: usize,
    /// Total device memory in MiB (or conservative adapter limit fallback on non-Apple wgpu).
    pub memory_mb: u64,
    /// Number of SMs / compute units (`0` when backend does not expose a CU count).
    pub compute_units: u32,
    pub is_gpu: bool,
    /// `true` for discrete GPUs (all CUDA devices and `wgpu::DeviceType::DiscreteGpu`),
    /// `false` for integrated/virtual GPUs, CPUs, or other adapters.
    pub is_discrete: bool,
    pub name: String,
    pub capabilities: DeviceCapabilities,
    /// Exact CubeCL wgpu selector `(kind, backend)` for `init_client`.
    pub wgpu_selector: Option<(WgpuDeviceKind, WgpuBackend)>,
}

/// Enumerates CUDA (on non-macOS hosts where the driver loads) and `wgpu` adapters.
///
/// Zero devices returns `Ok(Vec::new())` and never errors.
pub fn enumerate_devices() -> Result<Vec<DeviceInfo>, String> {
    let mut devices = Vec::new();

    #[cfg(not(target_os = "macos"))]
    enumerate_cuda_devices(&mut devices);

    enumerate_wgpu_devices(&mut devices);

    for (idx, dev) in devices.iter_mut().enumerate() {
        dev.id = idx;
    }
    Ok(devices)
}

#[cfg(not(target_os = "macos"))]
fn enumerate_cuda_devices(out: &mut Vec<DeviceInfo>) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: Checks dynamically for `libcuda` / `nvcuda` before invoking any symbol.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return;
        }
        if cudarc::driver::result::init().is_err() {
            return;
        }
        let Ok(count) = cudarc::driver::result::device::get_count() else {
            return;
        };
        if count <= 0 {
            return;
        }

        for ord in 0..count {
            let Ok(cu_dev) = cudarc::driver::result::device::get(ord) else {
                continue;
            };
            let raw_name = cudarc::driver::result::device::get_name(cu_dev)
                .unwrap_or_else(|_| format!("CUDA Device {ord}"));
            let name = sanitize_device_name(&raw_name);

            let sm_count = unsafe {
                cudarc::driver::result::device::get_attribute(
                    cu_dev,
                    cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                )
            }
            .ok()
            .filter(|&v| v > 0)
            .map(|v| v as u32)
            .unwrap_or(0);

            let query_grid_dim = |attr| -> u32 {
                unsafe { cudarc::driver::result::device::get_attribute(cu_dev, attr) }
                    .ok()
                    .filter(|&v| v > 0)
                    .map(|v| v as u32)
                    .unwrap_or(65535)
            };
            let max_grid_x = query_grid_dim(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
            );
            let max_grid_y = query_grid_dim(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
            );
            let max_grid_z = query_grid_dim(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
            );
            let max_workgroups_per_dim = max_grid_x.min(max_grid_y).min(max_grid_z);

            // Query total memory via `cuMemGetInfo` (binding primary ctx transiently via
            // `CudaContext::new`), falling back to `cuDeviceTotalMem_v2` if context creation fails.
            let mem_bytes = cudarc::driver::CudaContext::new(ord as usize)
                .and_then(|ctx| ctx.mem_get_info())
                .map(|(_free, total)| total)
                .or_else(|_| unsafe { cudarc::driver::result::device::total_mem(cu_dev) })
                .unwrap_or(0) as u64;

            out.push(DeviceInfo {
                id: 0,
                runtime: RuntimeKind::Cuda,
                backend: BackendKind::Cuda,
                runtime_index: ord as usize,
                memory_mb: mem_bytes / (1024 * 1024),
                compute_units: sm_count,
                is_gpu: true,
                is_discrete: true,
                name,
                capabilities: DeviceCapabilities {
                    shader_f16: true,
                    shader_float32_atomic: true,
                    max_storage_buffer_binding_size: mem_bytes,
                    max_buffer_size: mem_bytes,
                    max_workgroups_per_dim,
                },
                wgpu_selector: None,
            });
        }
    }));

    if result.is_err() {
        eprintln!("omp-lbm: CUDA enumeration caught unexpected driver panic; skipping CUDA");
    }
}

fn enumerate_wgpu_devices(out: &mut Vec<DeviceInfo>) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));

        // Track per-(wgpu::Backend, wgpu::DeviceType) ordinal so each `WgpuDevice` selector
        // matches `cubecl-wgpu`'s `select_from_adapter_list` indexing on that graphics API.
        let mut type_counts: HashMap<(wgpu::Backend, wgpu::DeviceType), usize> = HashMap::new();

        for (wgpu_idx, adapter) in adapters.iter().enumerate() {
            let info = adapter.get_info();
            let Some(wgpu_backend) = map_wgpu_backend(info.backend) else {
                continue;
            };

            let type_ord = {
                let entry = type_counts
                    .entry((info.backend, info.device_type))
                    .or_insert(0);
                let cur = *entry;
                *entry += 1;
                cur
            };

            let wgpu_kind = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => WgpuDeviceKind::DiscreteGpu(type_ord),
                wgpu::DeviceType::IntegratedGpu => WgpuDeviceKind::IntegratedGpu(type_ord),
                wgpu::DeviceType::VirtualGpu => WgpuDeviceKind::VirtualGpu(type_ord),
                wgpu::DeviceType::Cpu => WgpuDeviceKind::Cpu,
                wgpu::DeviceType::Other => WgpuDeviceKind::Other(type_ord),
            };

            let features = adapter.features();
            let limits = adapter.limits();

            let is_gpu = matches!(
                info.device_type,
                wgpu::DeviceType::DiscreteGpu
                    | wgpu::DeviceType::IntegratedGpu
                    | wgpu::DeviceType::VirtualGpu
            );
            let is_discrete = info.device_type == wgpu::DeviceType::DiscreteGpu;

            let backend = if info.device_type == wgpu::DeviceType::Cpu {
                BackendKind::Cpu
            } else {
                match info.backend {
                    wgpu::Backend::Metal => BackendKind::Metal,
                    wgpu::Backend::Vulkan => BackendKind::Vulkan,
                    wgpu::Backend::Dx12 => BackendKind::Dx12,
                    wgpu::Backend::Gl => BackendKind::Gl,
                    wgpu::Backend::BrowserWebGpu | wgpu::Backend::Noop => BackendKind::Other,
                }
            };

            let memory_mb = query_wgpu_vram_mb(adapter, &limits);
            let name = sanitize_device_name(if info.name.trim().is_empty() {
                "wgpu Adapter"
            } else {
                &info.name
            });

            out.push(DeviceInfo {
                id: 0,
                runtime: RuntimeKind::Wgpu,
                backend,
                runtime_index: wgpu_idx,
                memory_mb,
                compute_units: 0,
                is_gpu,
                is_discrete,
                name,
                capabilities: DeviceCapabilities {
                    shader_f16: features.contains(wgpu::Features::SHADER_F16),
                    shader_float32_atomic: features.contains(wgpu::Features::SHADER_FLOAT32_ATOMIC),
                    max_storage_buffer_binding_size: u64::from(
                        limits.max_storage_buffer_binding_size,
                    ),
                    max_buffer_size: limits.max_buffer_size,
                    max_workgroups_per_dim: limits.max_compute_workgroups_per_dimension,
                },
                wgpu_selector: Some((wgpu_kind, wgpu_backend)),
            });
        }
    }));

    if result.is_err() {
        eprintln!("omp-lbm: wgpu enumeration caught unexpected driver/ICD panic");
    }
}

fn map_wgpu_backend(backend: wgpu::Backend) -> Option<WgpuBackend> {
    match backend {
        wgpu::Backend::Vulkan => Some(WgpuBackend::Vulkan),
        wgpu::Backend::Metal => Some(WgpuBackend::Metal),
        wgpu::Backend::Dx12 => Some(WgpuBackend::Dx12),
        wgpu::Backend::Gl => Some(WgpuBackend::Gl),
        wgpu::Backend::BrowserWebGpu => Some(WgpuBackend::WebGpu),
        wgpu::Backend::Noop => None,
    }
}

/// Queries adapter memory in MiB.
///
/// On Apple Silicon / macOS Metal, reads `MTLDevice::recommendedMaxWorkingSetSize()` via
/// `wgpu_hal::api::Metal`. On Vulkan/DX12/GL/software adapters, `wgpu-hal` 0.30 does not
/// re-export `ash` or `windows` without extra direct dependencies, so we use the conservative
/// adapter buffer-limit fallback `(limits.max_buffer_size / (1024 * 1024)).min(4096)`.
fn query_wgpu_vram_mb(adapter: &wgpu::Adapter, limits: &wgpu::Limits) -> u64 {
    #[cfg(target_vendor = "apple")]
    {
        use objc2_metal::MTLDevice as _;
        let metal_bytes = unsafe {
            adapter
                .as_hal::<wgpu_hal::api::Metal>()
                .map(|hal_adapter| hal_adapter.raw_device().recommendedMaxWorkingSetSize())
        };
        if let Some(bytes) = metal_bytes {
            return bytes / (1024 * 1024);
        }
    }
    let _ = adapter;
    (limits.max_buffer_size / (1024 * 1024)).min(4096)
}

fn sanitize_device_name(raw: &str) -> String {
    raw.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
