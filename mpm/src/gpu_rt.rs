//! CubeCL `0.11.4` GPU runtime discovery, client setup, capability probing, and host staging
//! across `wgpu` (Metal / Vulkan / DX12 / GL / CPU) and CUDA.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once, OnceLock};

use cubecl::Device;
use cubecl::bytes::Bytes;
use cubecl::features::AtomicUsage;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{
    AutoGraphicsApi, MemoryConfiguration, RuntimeOptions, WgpuBackend, WgpuDevice, WgpuDeviceKind, WgpuInitError,
    try_init_setup,
};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub shader_float32_atomic: bool,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_workgroups_per_dim: u32,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub id: usize,
    pub runtime: RuntimeKind,
    pub backend: BackendKind,
    pub runtime_index: usize,
    pub memory_mb: u64,
    pub compute_units: u32,
    pub is_gpu: bool,
    pub is_discrete: bool,
    pub name: String,
    pub capabilities: DeviceCapabilities,
    pub wgpu_selector: Option<(WgpuDeviceKind, WgpuBackend)>,
}

/// Returns `true` when CUDA loads dynamically and reports at least one device.
#[cfg(not(target_os = "macos"))]
pub fn cuda_available() -> bool {
    let probe = catch_unwind(AssertUnwindSafe(|| {
        let present = unsafe { cudarc::driver::sys::is_culib_present() };
        if !present {
            return false;
        }
        if cudarc::driver::result::init().is_err() {
            return false;
        }
        cudarc::driver::result::device::get_count().map(|count| count > 0).unwrap_or(false)
    }));
    probe.unwrap_or(false)
}

#[cfg(target_os = "macos")]
pub fn cuda_available() -> bool {
    false
}

pub fn available_runtimes() -> Vec<&'static str> {
    let mut runtimes = vec!["wgpu"];
    if cuda_available() {
        runtimes.push("cuda");
    }
    runtimes
}

/// Enumerates CUDA (on non-macOS hosts) and `wgpu` adapters without allocating buffers.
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
    let result = catch_unwind(AssertUnwindSafe(|| {
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return;
        }
        if cudarc::driver::result::init().is_err() {
            return;
        }
        let Ok(count) = cudarc::driver::result::device::get_count() else {
            return;
        };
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
            let max_workgroups_per_dim =
                query_grid_dim(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)
                    .min(query_grid_dim(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y))
                    .min(query_grid_dim(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z));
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
        eprintln!("omp-mpm: CUDA enumeration caught unexpected driver panic; skipping CUDA");
    }
}

fn enumerate_wgpu_devices(out: &mut Vec<DeviceInfo>) {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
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
        eprintln!("omp-mpm: wgpu enumeration caught unexpected driver panic");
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
/// hardware GPU > discrete GPU > native compute API tier (CUDA > Metal/Vulkan/DX12 > GL/Other)
/// > larger VRAM > more SMs/CUs > lower device id.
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

pub fn select_dx12_vram_bytes(dedicated: u64, shared: u64, is_discrete: bool) -> Option<u64> {
    if is_discrete && dedicated > 0 {
        Some(dedicated)
    } else {
        let best = dedicated.max(shared);
        (best > 0).then_some(best)
    }
}

pub fn vram_fallback_from_limit_mb(max_buffer_size: u64) -> u64 {
    const ONE_TIB: u64 = 1024 * 1024 * 1024 * 1024;
    if max_buffer_size > ONE_TIB { 4096 } else { max_buffer_size / (1024 * 1024) }
}

pub fn parse_sysfs_hex_u32(text: &str) -> Option<u32> {
    let s = text.trim();
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    u32::from_str_radix(hex, 16).ok()
}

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

static CACHE_INIT: Once = Once::new();

pub fn resolve_cubecl_cache_dir_from(
    explicit: Option<&str>,
    xdg_cache: Option<&str>,
    home: Option<&str>,
    local_app_data: Option<&str>,
    temp_dir: &Path,
) -> (PathBuf, bool) {
    if let Some(dir) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return (PathBuf::from(dir), true);
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (xdg_cache, local_app_data);
        if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(h).join("Library").join("Caches").join("openmultiphysics").join("cubecl"), false);
        }
    }
    #[cfg(target_os = "windows")]
    {
        let _ = xdg_cache;
        if let Some(la) = local_app_data.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(la).join("openmultiphysics").join("cubecl"), false);
        }
        if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(h).join("AppData").join("Local").join("openmultiphysics").join("cubecl"), false);
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = local_app_data;
        if let Some(xdg) = xdg_cache.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(xdg).join("openmultiphysics").join("cubecl"), false);
        }
        if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
            return (PathBuf::from(h).join(".cache").join("openmultiphysics").join("cubecl"), false);
        }
    }
    (temp_dir.join("openmultiphysics-cubecl"), false)
}

fn ensure_dir_writable(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    let probe = dir.join(format!(".omp_cubecl_probe_{}", std::process::id()));
    std::fs::write(&probe, b"ok").map_err(|e| format!("write probe failed: {e}"))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

/// Configures CubeCL's persistent kernel/autotune cache root once per helper process.
pub fn init_cubecl_cache() {
    CACHE_INIT.call_once(|| {
        use cubecl::config::RuntimeConfig as _;
        let _ = cubecl::config::CubeClRuntimeConfig::get();

        let explicit = std::env::var("CUBECL_CACHE_DIR").ok();
        let xdg = std::env::var("XDG_CACHE_HOME").ok();
        let home = std::env::var("HOME").ok().or_else(|| std::env::var("USERPROFILE").ok());
        let local_app = std::env::var("LOCALAPPDATA").ok();
        let temp_dir = std::env::temp_dir();

        let (dir, is_explicit) = resolve_cubecl_cache_dir_from(
            explicit.as_deref(),
            xdg.as_deref(),
            home.as_deref(),
            local_app.as_deref(),
            &temp_dir,
        );

        match ensure_dir_writable(&dir) {
            Ok(()) => {
                cubecl::environment::set_root(dir);
            }
            Err(err) => {
                if is_explicit {
                    eprintln!(
                        "omp-mpm: CUBECL_CACHE_DIR '{}' is not writable ({err}); continuing without persistent kernel cache",
                        dir.display()
                    );
                } else {
                    let fallback = temp_dir.join("openmultiphysics-cubecl");
                    if fallback != dir && ensure_dir_writable(&fallback).is_ok() {
                        cubecl::environment::set_root(fallback);
                    } else {
                        eprintln!(
                            "omp-mpm: CubeCL cache directory '{}' is not writable ({err}); continuing without persistent kernel cache",
                            dir.display()
                        );
                    }
                }
            }
        }
    });
}

static INITIALIZED_WGPU: OnceLock<Mutex<HashSet<WgpuDevice>>> = OnceLock::new();

/// Selects a device (`device_id < 0` picks the best GPU via [`device_rank_key`]:
/// discrete GPU -> native API tier -> larger VRAM -> lower id). Logs a clear warning when only a
/// software/CPU adapter is available.
pub fn select_device(devices: &[DeviceInfo], device_id: i32, require_gpu: bool) -> Result<DeviceInfo, String> {
    if devices.is_empty() {
        return Err("no CubeCL compute device available".into());
    }
    if device_id >= 0 {
        let idx = device_id as usize;
        let dev = devices
            .get(idx)
            .ok_or_else(|| format!("invalid compute device id {device_id} ({} available)", devices.len()))?;
        if require_gpu && (!dev.is_gpu || dev.backend == BackendKind::Cpu) {
            return Err(format!("device {device_id} ({}) is not a hardware GPU", dev.name));
        }
        return Ok(dev.clone());
    }
    let best = devices.iter().max_by_key(|d| device_rank_key(d)).unwrap();
    if !best.is_gpu || best.backend == BackendKind::Cpu {
        eprintln!(
            "omp-mpm: WARNING: no hardware GPU adapter detected (only software/CPU adapter '{}' available)",
            best.name
        );
        if require_gpu {
            return Err("no hardware GPU device available (only software/CPU adapter found)".into());
        }
    }
    Ok(best.clone())
}

pub fn init_client(dev: &DeviceInfo) -> Result<Client, String> {
    init_cubecl_cache();
    match dev.runtime {
        RuntimeKind::Wgpu => init_wgpu_client(dev),
        RuntimeKind::Cuda => init_cuda_client(dev),
    }
}

fn init_wgpu_client(dev: &DeviceInfo) -> Result<Client, String> {
    let (kind, backend) =
        dev.wgpu_selector.clone().ok_or_else(|| format!("device {} ({}) has no wgpu selector", dev.id, dev.name))?;
    let wgpu_dev = WgpuDevice::new(kind).on(backend);

    let set = INITIALIZED_WGPU.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = set.lock().map_err(|_| "wgpu init registry mutex poisoned".to_string())?;

    if !guard.contains(&wgpu_dev) {
        let opts = RuntimeOptions { memory_config: MemoryConfiguration::ExclusivePages, ..Default::default() };
        let setup_res = catch_unwind(AssertUnwindSafe(|| try_init_setup::<AutoGraphicsApi>(&wgpu_dev, opts)));
        match setup_res {
            Ok(Ok(_)) | Ok(Err(WgpuInitError::Registration { .. })) => {
                guard.insert(wgpu_dev.clone());
            }
            Ok(Err(err)) => {
                return Err(format!("wgpu init failed for {} ({}): {err}", dev.id, dev.name));
            }
            Err(_) => {
                return Err(format!("wgpu init panicked for {} ({})", dev.id, dev.name));
            }
        }
    }
    drop(guard);

    catch_unwind(AssertUnwindSafe(|| Device::Wgpu(wgpu_dev).client()))
        .map_err(|_| format!("wgpu client creation panicked for {} ({})", dev.id, dev.name))
}

#[cfg(not(target_os = "macos"))]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    if !cuda_available() {
        return Err(format!("CUDA driver unavailable for {} ({})", dev.id, dev.name));
    }
    let idx = dev.runtime_index;
    catch_unwind(AssertUnwindSafe(|| Device::Cuda(cubecl::device::CudaDevice::new(idx)).client()))
        .map_err(|_| format!("CUDA client init failed for {} ({})", dev.id, dev.name))
}

#[cfg(target_os = "macos")]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    Err(format!("CUDA runtime is not compiled on macOS (device {} {})", dev.id, dev.name))
}

pub fn refine_capabilities(base: &DeviceCapabilities, client: &Client) -> DeviceCapabilities {
    let props = client.properties();
    let f32_atomic_supported = base.shader_float32_atomic
        && props
            .features
            .atomic_type_usage(Type::atomic(f32::elem_type_native().with_vector_size(1)))
            .contains(AtomicUsage::Add);
    DeviceCapabilities {
        shader_float32_atomic: f32_atomic_supported,
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size,
        max_buffer_size: base.max_buffer_size,
        max_workgroups_per_dim: base.max_workgroups_per_dim,
    }
}

/// Host-device staging helpers wrapping CubeCL `Client`.
pub struct HostStaging;

impl HostStaging {
    pub fn upload_slice<T: CubeElement>(client: &Client, data: &[T]) -> Handle {
        client.create_from_slice(T::as_bytes(data))
    }

    pub fn write_bytes(client: &Client, handle: &Handle, bytes: &[u8]) {
        client.write(handle, Bytes::from_bytes_vec(bytes.to_vec()));
    }

    pub fn read_many_sync(client: &Client, handles: Vec<Handle>) -> Result<Vec<Vec<u8>>, String> {
        pollster::block_on(async move {
            client
                .read_async(handles)
                .await
                .map(|list| list.into_iter().map(|b| b.to_vec()).collect())
                .map_err(|e| format!("device read_async failed: {e:?}"))
        })
    }

    pub fn read_typed<T: CubeElement>(client: &Client, handle: Handle) -> Result<Vec<T>, String> {
        let bytes =
            client.read_one(handle).map(|b| b.to_vec()).map_err(|e| format!("device read_one failed: {e:?}"))?;
        Ok(T::from_bytes(&bytes).to_vec())
    }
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
                shader_float32_atomic: true,
                max_storage_buffer_binding_size: memory_mb * 1024 * 1024,
                max_buffer_size: memory_mb * 1024 * 1024,
                max_workgroups_per_dim: 65535,
            },
            wgpu_selector: None,
        }
    }

    #[test]
    fn select_device_unified_ranking_and_vram_helpers() {
        let devs = vec![
            mk_dev(0, RuntimeKind::Wgpu, BackendKind::Cpu, false, false, 65536),
            mk_dev(1, RuntimeKind::Wgpu, BackendKind::Vulkan, true, false, 16384),
            mk_dev(2, RuntimeKind::Wgpu, BackendKind::Vulkan, true, true, 8192),
            mk_dev(3, RuntimeKind::Wgpu, BackendKind::Vulkan, true, true, 24576),
        ];
        assert_eq!(select_device(&devs, -1, true).unwrap().id, 3);
        let cpu_only = vec![mk_dev(0, RuntimeKind::Wgpu, BackendKind::Cpu, false, false, 4096)];
        assert!(select_device(&cpu_only, -1, true).is_err());
        assert_eq!(select_device(&cpu_only, -1, false).unwrap().id, 0);

        let gib = 1024_u64 * 1024 * 1024;
        assert_eq!(select_vulkan_vram_bytes(&[(16 * gib, 0x1), (32 * gib, 0x0)], true), Some(16 * gib));
        assert_eq!(select_dx12_vram_bytes(24 * gib, 32 * gib, true), Some(24 * gib));
        assert_eq!(vram_fallback_from_limit_mb(24 * gib), 24 * 1024);
        assert_eq!(vram_fallback_from_limit_mb(1_u64 << 52), 4096);
    }
}
