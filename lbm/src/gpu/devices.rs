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
            let raw_name =
                cudarc::driver::result::device::get_name(cu_dev).unwrap_or_else(|_| format!("CUDA Device {ord}"));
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
            let max_grid_x =
                query_grid_dim(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X);
            let max_grid_y =
                query_grid_dim(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y);
            let max_grid_z =
                query_grid_dim(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z);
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
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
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
                let entry = type_counts.entry((info.backend, info.device_type)).or_insert(0);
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
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::VirtualGpu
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

            let memory_mb = query_wgpu_vram_mb(adapter, &info, &limits, out);
            let name = sanitize_device_name(if info.name.trim().is_empty() { "wgpu Adapter" } else { &info.name });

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
                    max_storage_buffer_binding_size: u64::from(limits.max_storage_buffer_binding_size),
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

/// Unified cross-helper device ranking key (higher is better):
/// 1. Hardware GPU (`is_gpu && backend != Cpu`) over software/CPU adapters.
/// 2. Discrete GPU (`is_discrete`) over integrated/virtual GPUs.
/// 3. Native compute API tier: CUDA (3) > Metal/Vulkan/DX12 (2) > GL/Other (1) > CPU (0).
/// 4. Larger VRAM (`memory_mb`).
/// 5. More compute units / SMs (`compute_units`).
/// 6. Deterministic lower device `id` tie-breaker.
pub fn device_rank_key(d: &DeviceInfo) -> (u8, u8, u8, u64, u32, std::cmp::Reverse<usize>) {
    let hw_gpu = u8::from(d.is_gpu && d.backend != BackendKind::Cpu);
    let discrete = u8::from(hw_gpu != 0 && d.is_discrete);
    let api_tier = if hw_gpu == 0 {
        0
    } else if d.runtime == RuntimeKind::Cuda {
        3
    } else {
        match d.backend {
            BackendKind::Cuda => 3,
            BackendKind::Metal | BackendKind::Vulkan | BackendKind::Dx12 => 2,
            BackendKind::Gl | BackendKind::Other => 1,
            BackendKind::Cpu => 0,
        }
    };
    (hw_gpu, discrete, api_tier, d.memory_mb, d.compute_units, std::cmp::Reverse(d.id))
}

/// Returns the index in `devices` of the highest-ranked compute device, or `None` if empty.
pub fn select_best_device_index(devices: &[DeviceInfo]) -> Option<usize> {
    devices.iter().enumerate().max_by_key(|(_, d)| device_rank_key(d)).map(|(i, _)| i)
}

/// Selects the best device index in `devices` and logs a clear warning to stderr when only a
/// software/CPU adapter is available.
pub fn select_best_device_index_with_warning(devices: &[DeviceInfo]) -> Option<usize> {
    let idx = select_best_device_index(devices)?;
    let dev = &devices[idx];
    if !dev.is_gpu || dev.backend == BackendKind::Cpu {
        eprintln!(
            "omp-lbm: WARNING: no hardware GPU adapter detected; falling back to software/CPU adapter '{}' (performance will be severely degraded)",
            dev.name
        );
    }
    Some(idx)
}

/// Computes total VRAM in bytes from Vulkan `(heap_size, heap_flags_raw)` entries.
///
/// Sums all `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` (`0x1`) heaps when present. For non-discrete
/// adapters without device-local heaps (e.g. unified/software adapters), falls back to the
/// largest available memory heap.
pub fn select_vulkan_vram_bytes(heaps: &[(u64, u32)], is_discrete: bool) -> Option<u64> {
    const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x1;
    let mut device_local_sum = 0_u64;
    let mut max_any = 0_u64;
    for &(size, flags) in heaps {
        if (flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
            device_local_sum = device_local_sum.saturating_add(size);
        }
        max_any = max_any.max(size);
    }
    if device_local_sum > 0 {
        Some(device_local_sum)
    } else if !is_discrete && max_any > 0 {
        Some(max_any)
    } else {
        None
    }
}

/// Computes adapter memory in bytes from DXGI `DedicatedVideoMemory` and `SharedSystemMemory`.
pub fn select_dx12_vram_bytes(dedicated: u64, shared: u64, is_discrete: bool) -> Option<u64> {
    if is_discrete && dedicated > 0 {
        Some(dedicated)
    } else {
        let best = dedicated.max(shared);
        (best > 0).then_some(best)
    }
}

/// Converts `wgpu::Limits::max_buffer_size` to MiB without artificially clamping >4 GiB cards,
/// while guarding against sentinel unbounded limits (such as `1 << 52` or `u64::MAX`).
pub fn vram_fallback_from_limit_mb(max_buffer_size: u64) -> u64 {
    const ONE_TIB: u64 = 1024 * 1024 * 1024 * 1024;
    if max_buffer_size > ONE_TIB {
        4096
    } else {
        max_buffer_size / (1024 * 1024)
    }
}

/// Parses a Linux sysfs hex PCI ID (e.g. `"0x1002\n"` or `"10de"`).
pub fn parse_sysfs_hex_u32(text: &str) -> Option<u32> {
    let s = text.trim();
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    u32::from_str_radix(hex, 16).ok()
}

/// Parses a Linux sysfs decimal byte counter (e.g. `mem_info_vram_total`).
pub fn parse_sysfs_u64(text: &str) -> Option<u64> {
    text.trim().parse::<u64>().ok()
}

#[cfg(target_os = "linux")]
fn query_linux_drm_sysfs_vram_bytes(vendor: u32, device: u32) -> Option<u64> {
    if vendor == 0 || device == 0 {
        return None;
    }
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        let v_ok = std::fs::read_to_string(dev_dir.join("vendor"))
            .ok()
            .and_then(|s| parse_sysfs_hex_u32(&s))
            .is_some_and(|v| v == vendor);
        if !v_ok {
            continue;
        }
        let d_ok = std::fs::read_to_string(dev_dir.join("device"))
            .ok()
            .and_then(|s| parse_sysfs_hex_u32(&s))
            .is_some_and(|d| d == device);
        if !d_ok {
            continue;
        }
        for file in ["mem_info_vram_total", "local_mem_size"] {
            if let Some(bytes) = std::fs::read_to_string(dev_dir.join(file))
                .ok()
                .and_then(|s| parse_sysfs_u64(&s))
                .filter(|&b| b > 0)
            {
                return Some(bytes);
            }
        }
    }
    None
}

/// Matches a wgpu NVIDIA adapter against already-enumerated CUDA devices when available.
fn match_existing_cuda_vram_mb(info: &wgpu::AdapterInfo, existing: &[DeviceInfo]) -> Option<u64> {
    if info.vendor != 0x10de {
        return None;
    }
    let wname = sanitize_device_name(&info.name).to_ascii_lowercase();
    if wname.is_empty() {
        return None;
    }
    existing
        .iter()
        .filter(|d| d.runtime == RuntimeKind::Cuda && d.memory_mb > 0)
        .find(|d| {
            let cname = d.name.to_ascii_lowercase();
            cname == wname || cname.contains(&wname) || wname.contains(&cname)
        })
        .map(|d| d.memory_mb)
}

/// Queries adapter memory in MiB without artificially clamping >4 GiB cards.
///
/// Query hierarchy:
/// 1. Apple Metal: `MTLDevice::recommendedMaxWorkingSetSize()` via `wgpu_hal::api::Metal`.
/// 2. Vulkan (Linux/Windows): `vkGetPhysicalDeviceMemoryProperties` device-local heaps via `wgpu_hal::api::Vulkan`.
/// 3. DX12 (Windows): `IDXGIAdapter2::GetDesc2()` `DedicatedVideoMemory` / `SharedSystemMemory` via `wgpu_hal::api::Dx12`.
/// 4. Linux DRM sysfs (`mem_info_vram_total` / `local_mem_size`) matched by PCI `(vendor, device)`.
/// 5. Already-enumerated CUDA device match for NVIDIA adapters.
/// 6. Unclamped `limits.max_buffer_size` fallback (guarded only against >1 TiB sentinel limits).
fn query_wgpu_vram_mb(
    adapter: &wgpu::Adapter,
    info: &wgpu::AdapterInfo,
    limits: &wgpu::Limits,
    existing: &[DeviceInfo],
) -> u64 {
    #[cfg(target_vendor = "apple")]
    {
        use objc2_metal::MTLDevice as _;
        let metal_bytes = unsafe {
            adapter
                .as_hal::<wgpu_hal::api::Metal>()
                .map(|hal_adapter| hal_adapter.raw_device().recommendedMaxWorkingSetSize())
        };
        if let Some(bytes) = metal_bytes.filter(|&b| b > 0) {
            return bytes / (1024 * 1024);
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        let vk_bytes = unsafe {
            adapter.as_hal::<wgpu_hal::api::Vulkan>().and_then(|hal_adapter| {
                let raw_inst = hal_adapter.shared_instance().raw_instance();
                let phd = hal_adapter.raw_physical_device();
                let props = raw_inst.get_physical_device_memory_properties(phd);
                let count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
                let mut heaps = Vec::with_capacity(count);
                for h in &props.memory_heaps[..count] {
                    heaps.push((h.size, h.flags.as_raw()));
                }
                select_vulkan_vram_bytes(&heaps, info.device_type == wgpu::DeviceType::DiscreteGpu)
            })
        };
        if let Some(bytes) = vk_bytes {
            return bytes / (1024 * 1024);
        }
    }

    #[cfg(target_os = "windows")]
    {
        let dx12_bytes = unsafe {
            adapter.as_hal::<wgpu_hal::api::Dx12>().and_then(|hal_adapter| {
                hal_adapter.raw_adapter().GetDesc2().ok().and_then(|desc| {
                    select_dx12_vram_bytes(
                        desc.DedicatedVideoMemory as u64,
                        desc.SharedSystemMemory as u64,
                        info.device_type == wgpu::DeviceType::DiscreteGpu,
                    )
                })
            })
        };
        if let Some(bytes) = dx12_bytes {
            return bytes / (1024 * 1024);
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Some(bytes) = query_linux_drm_sysfs_vram_bytes(info.vendor, info.device) {
            return bytes / (1024 * 1024);
        }
    }

    if let Some(mb) = match_existing_cuda_vram_mb(info, existing) {
        return mb;
    }

    let _ = adapter;
    vram_fallback_from_limit_mb(limits.max_buffer_size)
}

fn sanitize_device_name(raw: &str) -> String {
    raw.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_dev(
        id: usize,
        runtime: RuntimeKind,
        backend: BackendKind,
        is_gpu: bool,
        is_discrete: bool,
        memory_mb: u64,
    ) -> DeviceInfo {
        DeviceInfo {
            id,
            runtime,
            backend,
            runtime_index: id,
            memory_mb,
            compute_units: 0,
            is_gpu,
            is_discrete,
            name: format!("Dev {id}"),
            capabilities: DeviceCapabilities {
                shader_f16: true,
                shader_float32_atomic: true,
                max_storage_buffer_binding_size: memory_mb * 1024 * 1024,
                max_buffer_size: memory_mb * 1024 * 1024,
                max_workgroups_per_dim: 65535,
            },
            wgpu_selector: None,
        }
    }

    #[test]
    fn device_ranking_prefers_discrete_then_api_then_vram() {
        let devs = vec![
            mk_dev(0, RuntimeKind::Wgpu, BackendKind::Cpu, false, false, 65536),
            mk_dev(1, RuntimeKind::Wgpu, BackendKind::Vulkan, true, false, 16384),
            mk_dev(2, RuntimeKind::Wgpu, BackendKind::Vulkan, true, true, 8192),
            mk_dev(3, RuntimeKind::Wgpu, BackendKind::Vulkan, true, true, 24576),
        ];
        assert_eq!(select_best_device_index(&devs), Some(3));

        // CUDA discrete beats Vulkan discrete even with same VRAM; tie-break picks lower id.
        let devs2 = vec![
            mk_dev(0, RuntimeKind::Wgpu, BackendKind::Vulkan, true, true, 24576),
            mk_dev(1, RuntimeKind::Cuda, BackendKind::Cuda, true, true, 24576),
            mk_dev(2, RuntimeKind::Cuda, BackendKind::Cuda, true, true, 24576),
        ];
        assert_eq!(select_best_device_index(&devs2), Some(1));

        // CPU-only falls back to index 0 deterministically.
        let cpu_only = vec![mk_dev(0, RuntimeKind::Wgpu, BackendKind::Cpu, false, false, 4096)];
        assert_eq!(select_best_device_index(&cpu_only), Some(0));
    }

    #[test]
    fn vram_helpers_handle_large_cards_and_sysfs_parsing() {
        let gib = 1024_u64 * 1024 * 1024;
        // Vulkan 24 GiB discrete + 64 GiB host heap -> 24 GiB (not clamped to 4 GiB).
        let vk_24g = select_vulkan_vram_bytes(&[(24 * gib, 0x1), (64 * gib, 0x0)], true);
        assert_eq!(vk_24g, Some(24 * gib));
        // Vulkan non-ReBAR split 16 GiB (15.75 GiB + 256 MiB both DEVICE_LOCAL) -> 16 GiB.
        let mib = 1024_u64 * 1024;
        let vk_split = select_vulkan_vram_bytes(&[(16128 * mib, 0x1), (256 * mib, 0x1), (32 * gib, 0x0)], true);
        assert_eq!(vk_split, Some(16384 * mib));
        // Integrated GPU with no DEVICE_LOCAL heap falls back to largest heap.
        assert_eq!(select_vulkan_vram_bytes(&[(16 * gib, 0x0)], false), Some(16 * gib));

        // DX12 discrete 24 GiB vs integrated 128 MiB dedicated + 16 GiB shared.
        assert_eq!(select_dx12_vram_bytes(24 * gib, 32 * gib, true), Some(24 * gib));
        assert_eq!(select_dx12_vram_bytes(128 * mib, 16 * gib, false), Some(16 * gib));

        // Unclamped fallback preserves 24 GiB while guarding against >1 TiB sentinels.
        assert_eq!(vram_fallback_from_limit_mb(24 * gib), 24 * 1024);
        assert_eq!(vram_fallback_from_limit_mb(1_u64 << 52), 4096);

        // Sysfs parsers.
        assert_eq!(parse_sysfs_hex_u32("0x1002\n"), Some(0x1002));
        assert_eq!(parse_sysfs_hex_u32("10de"), Some(0x10de));
        assert_eq!(parse_sysfs_u64("25769803776\n"), Some(24 * gib));
    }
}
