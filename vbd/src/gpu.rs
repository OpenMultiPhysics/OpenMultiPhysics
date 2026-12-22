//! Cross-vendor CubeCL `0.11.4` (`wgpu` Metal/Vulkan/DX12 and `cuda`) GPU backend for
//! Unified Vertex Block Descent (VBD / AVBD) over graph-colored independent vertex sets.
//!
//! Zero atomics are used inside solver color iterations; a single atomic CAS pass at the end
//! of each substep accumulates contact reaction wrenches on coupled rigid-body colliders.

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once, OnceLock};
use std::time::Instant;

use cubecl::Device;
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{
    AutoGraphicsApi, MemoryConfiguration, RuntimeOptions, WgpuBackend, WgpuDevice, WgpuDeviceKind, WgpuInitError,
    try_init_setup,
};
use serde::{Deserialize, Serialize};

use crate::constraints::{
    Collider, SelfContactList, SelfContactScratch, VbdProblem, VbdStepStats, build_self_contacts_into, vadd, vnorm,
    vscale,
};

const VBD_WORKGROUP: u32 = 64;
const VBD_MAX_GRID_X: u32 = 32768;

#[inline]
fn linear_dispatch_64(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(VBD_WORKGROUP).max(1);
    let gx = n_groups.min(VBD_MAX_GRID_X);
    let gy = n_groups.div_ceil(VBD_MAX_GRID_X);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(VBD_WORKGROUP))
}

// ------------------------------------------------------------------ Device discovery & staging

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    pub wgpu_selector: Option<(WgpuDeviceKind, WgpuBackend)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceSummary {
    pub id: usize,
    pub name: String,
    pub runtime: String,
    pub backend: String,
    pub memory_mb: u64,
    pub is_gpu: bool,
}

impl From<&DeviceInfo> for DeviceSummary {
    fn from(d: &DeviceInfo) -> Self {
        Self {
            id: d.id,
            name: d.name.clone(),
            runtime: d.runtime.as_str().to_string(),
            backend: d.backend.as_str().to_string(),
            memory_mb: d.memory_mb,
            is_gpu: d.is_gpu,
        }
    }
}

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
        cudarc::driver::result::device::get_count().map(|c| c > 0).unwrap_or(false)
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
    let _ = catch_unwind(AssertUnwindSafe(|| {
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
                wgpu_selector: None,
            });
        }
    }));
}

fn enumerate_wgpu_devices(out: &mut Vec<DeviceInfo>) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
        let mut type_counts: std::collections::HashMap<(wgpu::Backend, wgpu::DeviceType), usize> =
            std::collections::HashMap::new();

        for (wgpu_idx, adapter) in adapters.iter().enumerate() {
            let info = adapter.get_info();
            let Some(wgpu_backend) = map_wgpu_backend(info.backend) else {
                continue;
            };
            let type_ord = {
                let e = type_counts.entry((info.backend, info.device_type)).or_insert(0);
                let cur = *e;
                *e += 1;
                cur
            };
            let wgpu_kind = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => WgpuDeviceKind::DiscreteGpu(type_ord),
                wgpu::DeviceType::IntegratedGpu => WgpuDeviceKind::IntegratedGpu(type_ord),
                wgpu::DeviceType::VirtualGpu => WgpuDeviceKind::VirtualGpu(type_ord),
                wgpu::DeviceType::Cpu => WgpuDeviceKind::Cpu,
                wgpu::DeviceType::Other => WgpuDeviceKind::Other(type_ord),
            };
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
            let limits = adapter.limits();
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
                wgpu_selector: Some((wgpu_kind, wgpu_backend)),
            });
        }
    }));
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
                        "omp-vbd: CUBECL_CACHE_DIR '{}' is not writable ({err}); continuing without persistent kernel cache",
                        dir.display()
                    );
                } else {
                    let fallback = temp_dir.join("openmultiphysics-cubecl");
                    if fallback != dir && ensure_dir_writable(&fallback).is_ok() {
                        cubecl::environment::set_root(fallback);
                    } else {
                        eprintln!(
                            "omp-vbd: CubeCL cache directory '{}' is not writable ({err}); continuing without persistent kernel cache",
                            dir.display()
                        );
                    }
                }
            }
        }
    });
}

static INITIALIZED_WGPU: OnceLock<Mutex<HashSet<WgpuDevice>>> = OnceLock::new();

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
                return Err(format!("wgpu init failed for device {} ({}): {err}", dev.id, dev.name));
            }
            Err(_) => {
                return Err(format!("wgpu init panicked for device {} ({})", dev.id, dev.name));
            }
        }
    }
    drop(guard);

    catch_unwind(AssertUnwindSafe(|| Device::Wgpu(wgpu_dev).client()))
        .map_err(|_| format!("wgpu client creation panicked for device {} ({})", dev.id, dev.name))
}

#[cfg(not(target_os = "macos"))]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    if !cuda_available() {
        return Err(format!("CUDA driver unavailable for device {} ({})", dev.id, dev.name));
    }
    let idx = dev.runtime_index;
    catch_unwind(AssertUnwindSafe(|| Device::Cuda(cubecl::device::CudaDevice::new(idx)).client()))
        .map_err(|_| format!("CUDA client init failed for device {} ({})", dev.id, dev.name))
}

#[cfg(target_os = "macos")]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    Err(format!("CUDA runtime not compiled on macOS (device {} {})", dev.id, dev.name))
}

/// Selects the best hardware GPU device from `devices` via [`device_rank_key`], logging a clear
/// warning when only a software/CPU adapter is available.
pub fn select_best_device_from(devices: &[DeviceInfo], requested_id: i32) -> Result<DeviceInfo, String> {
    if devices.is_empty() {
        return Err("no GPU or compute device found".into());
    }
    if requested_id >= 0 {
        let id = requested_id as usize;
        return devices
            .iter()
            .find(|d| d.id == id)
            .cloned()
            .ok_or_else(|| format!("compute device id {requested_id} not found"));
    }
    let best = devices.iter().max_by_key(|d| device_rank_key(d)).ok_or_else(|| "no compute device found".to_string())?;
    if !best.is_gpu || best.backend == BackendKind::Cpu {
        eprintln!(
            "omp-vbd: WARNING: no hardware GPU adapter detected (only software/CPU adapter '{}' available); falling back to CPU solver",
            best.name
        );
        return Err("no GPU compute device found (only CPU wgpu adapter available)".into());
    }
    Ok(best.clone())
}

pub fn select_best_device(requested_id: i32) -> Result<DeviceInfo, String> {
    let devices = enumerate_devices()?;
    select_best_device_from(&devices, requested_id)
}

pub struct HostStaging;

impl HostStaging {
    pub fn upload_slice<T: CubeElement>(client: &Client, data: &[T]) -> Handle {
        client.create_from_slice(T::as_bytes(data))
    }

    pub fn write_bytes(client: &Client, handle: &Handle, bytes: &[u8]) {
        client.write(handle, Bytes::from_bytes_vec(bytes.to_vec()));
    }

    pub fn read_typed<T: CubeElement>(client: &Client, handle: Handle) -> Result<Vec<T>, String> {
        let bytes =
            client.read_one(handle).map(|b| b.to_vec()).map_err(|e| format!("device read_one failed: {e:?}"))?;
        Ok(T::from_bytes(&bytes).to_vec())
    }

    pub fn sync(client: &Client) -> Result<(), String> {
        pollster::block_on(client.sync()).map_err(|e| format!("device sync failed: {e:?}"))
    }
}

// ------------------------------------------------------------------ CubeCL kernels

#[cube]
fn atomic_add_f32_cas(target: &[Atomic<u32>], idx: usize, delta: f32) {
    let mut old = target[idx].load();
    loop {
        let new_f = f32::reinterpret(old) + delta;
        let new = u32::reinterpret(new_f);
        let prev = target[idx].compare_exchange_weak(old, new);
        if prev == old {
            break;
        }
        old = prev;
    }
}

#[cube]
fn atomic_max_f32_cas(target: &[Atomic<u32>], idx: usize, val: f32) {
    let mut old = target[idx].load();
    loop {
        let cur = f32::reinterpret(old);
        if cur >= val {
            break;
        }
        let new = u32::reinterpret(val);
        let prev = target[idx].compare_exchange_weak(old, new);
        if prev == old {
            break;
        }
        old = prev;
    }
}

#[cube]
fn atomic_min_f32_cas(target: &[Atomic<u32>], idx: usize, val: f32) {
    let mut old = target[idx].load();
    loop {
        let cur = f32::reinterpret(old);
        if cur <= val {
            break;
        }
        let new = u32::reinterpret(val);
        let prev = target[idx].compare_exchange_weak(old, new);
        if prev == old {
            break;
        }
        old = prev;
    }
}

#[cube]
fn qrot_cube(qw: f32, qx: f32, qy: f32, qz: f32, vx: f32, vy: f32, vz: f32) -> (f32, f32, f32) {
    let tx = 2.0_f32 * (qy * vz - qz * vy);
    let ty = 2.0_f32 * (qz * vx - qx * vz);
    let tz = 2.0_f32 * (qx * vy - qy * vx);
    (vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx))
}

#[cube]
fn sgn_f32(x: f32) -> f32 {
    select(x >= 0.0_f32, 1.0_f32, -1.0_f32)
}

#[cube]
fn two_sum_f32(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

#[cube]
fn accum_hi_lo(hi: f32, lo: f32, delta: f32) -> (f32, f32) {
    let (s, e1) = two_sum_f32(hi, delta);
    two_sum_f32(s, lo + e1)
}

#[cube]
fn diff_pos_base_cube(pos: &[f32], a: usize, b: usize, nv: usize) -> (f32, f32, f32) {
    let a3 = a * 3usize;
    let b3 = b * 3usize;
    let lo_off = 3usize * nv;
    let dx = (pos[a3] - pos[b3]) + (pos[lo_off + a3] - pos[lo_off + b3]);
    let dy = (pos[a3 + 1usize] - pos[b3 + 1usize]) + (pos[lo_off + a3 + 1usize] - pos[lo_off + b3 + 1usize]);
    let dz = (pos[a3 + 2usize] - pos[b3 + 2usize]) + (pos[lo_off + a3 + 2usize] - pos[lo_off + b3 + 2usize]);
    (dx, dy, dz)
}

#[cube]
fn diff_pos_cube(pos: &[f32], du: &[f32], a: usize, b: usize, nv: usize) -> (f32, f32, f32) {
    let a3 = a * 3usize;
    let b3 = b * 3usize;
    let lo_off = 3usize * nv;
    let dx = ((pos[a3] - pos[b3]) + (pos[lo_off + a3] - pos[lo_off + b3])) + (du[a3] - du[b3]);
    let dy = ((pos[a3 + 1usize] - pos[b3 + 1usize]) + (pos[lo_off + a3 + 1usize] - pos[lo_off + b3 + 1usize]))
        + (du[a3 + 1usize] - du[b3 + 1usize]);
    let dz = ((pos[a3 + 2usize] - pos[b3 + 2usize]) + (pos[lo_off + a3 + 2usize] - pos[lo_off + b3 + 2usize]))
        + (du[a3 + 2usize] - du[b3 + 2usize]);
    (dx, dy, dz)
}

#[cube]
fn tet_barrier_step_cube(j_cur: f32, wx: f32, wy: f32, wz: f32, dx: f32, dy: f32, dz: f32, alpha: f32) -> f32 {
    let mut out = alpha;
    let dj = wx * dx + wy * dy + wz * dz;
    if dj < -1.0e-18_f32 {
        if j_cur <= 0.0_f32 {
            out = 0.0_f32;
        } else {
            let half_j = 0.5_f32 * j_cur;
            let j_target = if 0.02_f32 < half_j { 0.02_f32 } else { half_j };
            if j_cur + dj < j_target {
                let mut a = 0.9_f32 * (j_cur - j_target) / (-dj);
                if a < 0.0_f32 {
                    a = 0.0_f32;
                } else if a > 1.0_f32 {
                    a = 1.0_f32;
                }
                if a < out {
                    out = a;
                }
            }
        }
    }
    out
}

/// Evaluates collider SDF `(phi, nx, ny, nz)` from collider-relative coordinates `(rx, ry, rz)`
/// computed in shifted origin coordinates (`(pos_hi - c_hi) + (pos_lo - c_lo) + du`).
#[cube]
fn collider_sdf_rel_cube(colliders: &[f32], cid: usize, rx: f32, ry: f32, rz: f32) -> (f32, f32, f32, f32) {
    let b = cid * 24usize;
    let qw = colliders[b + 3usize];
    let qx = colliders[b + 4usize];
    let qy = colliders[b + 5usize];
    let qz = colliders[b + 6usize];
    let kind = (colliders[b + 13usize] + 0.5_f32).floor() as u32;
    let d0 = colliders[b + 14usize];
    let d1 = colliders[b + 15usize];
    let d2 = colliders[b + 16usize];

    let mut phi = 1.0e6_f32;
    let mut nx = 0.0_f32;
    let mut ny = 0.0_f32;
    let mut nz = 1.0_f32;

    if kind == 1u32 {
        // Sphere
        let r_rad = d0.abs().max(1.0e-6_f32);
        let dist = (rx * rx + ry * ry + rz * rz).sqrt();
        if dist < 1.0e-8_f32 {
            phi = -r_rad;
        } else {
            let inv = 1.0_f32 / dist;
            phi = dist - r_rad;
            nx = rx * inv;
            ny = ry * inv;
            nz = rz * inv;
        }
    } else if kind == 0u32 {
        // Box
        let (xlx, xly, xlz) = qrot_cube(qw, -qx, -qy, -qz, rx, ry, rz);
        let hx = 0.5_f32 * d0.abs().max(1.0e-6_f32);
        let hy = 0.5_f32 * d1.abs().max(1.0e-6_f32);
        let hz = 0.5_f32 * d2.abs().max(1.0e-6_f32);
        let qbx = xlx.abs() - hx;
        let qby = xly.abs() - hy;
        let qbz = xlz.abs() - hz;
        let max_q = qbx.max(qby).max(qbz);
        let pxp = qbx.max(0.0_f32);
        let pyp = qby.max(0.0_f32);
        let pzp = qbz.max(0.0_f32);
        let dp = (pxp * pxp + pyp * pyp + pzp * pzp).sqrt();
        let mut nlx = 0.0_f32;
        let mut nly = 0.0_f32;
        let mut nlz = 0.0_f32;
        if max_q > 0.0_f32 && dp > 1.0e-12_f32 {
            phi = dp;
            nlx = sgn_f32(xlx) * pxp / dp;
            nly = sgn_f32(xly) * pyp / dp;
            nlz = sgn_f32(xlz) * pzp / dp;
        } else {
            phi = max_q;
            if qbx >= qby && qbx >= qbz {
                nlx = sgn_f32(xlx);
            } else if qby >= qbz {
                nly = sgn_f32(xly);
            } else {
                nlz = sgn_f32(xlz);
            }
        }
        let (wnx, wny, wnz) = qrot_cube(qw, qx, qy, qz, nlx, nly, nlz);
        nx = wnx;
        ny = wny;
        nz = wnz;
    } else if kind == 3u32 {
        // Capsule
        let (xlx, xly, xlz) = qrot_cube(qw, -qx, -qy, -qz, rx, ry, rz);
        let r_rad = d0.abs().max(1.0e-6_f32);
        let half_h = 0.5_f32 * d1.abs();
        let ax = (d2 + 0.5_f32).floor() as u32;
        let mut clx = 0.0_f32;
        let mut cly = 0.0_f32;
        let mut clz = 0.0_f32;
        if ax == 0u32 {
            clx = xlx.clamp(-half_h, half_h);
        } else if ax == 1u32 {
            cly = xly.clamp(-half_h, half_h);
        } else {
            clz = xlz.clamp(-half_h, half_h);
        }
        let dx = xlx - clx;
        let dy = xly - cly;
        let dz = xlz - clz;
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let mut nlx = 0.0_f32;
        let mut nly = 0.0_f32;
        let mut nlz = 1.0_f32;
        if dist < 1.0e-8_f32 {
            phi = -r_rad;
            if ax == 2u32 {
                nlx = 1.0_f32;
                nlz = 0.0_f32;
            }
        } else {
            let inv = 1.0_f32 / dist;
            phi = dist - r_rad;
            nlx = dx * inv;
            nly = dy * inv;
            nlz = dz * inv;
        }
        let (wnx, wny, wnz) = qrot_cube(qw, qx, qy, qz, nlx, nly, nlz);
        nx = wnx;
        ny = wny;
        nz = wnz;
    } else {
        // Cylinder
        let (xlx, xly, xlz) = qrot_cube(qw, -qx, -qy, -qz, rx, ry, rz);
        let r_rad = d0.abs().max(1.0e-6_f32);
        let half_h = 0.5_f32 * d1.abs().max(1.0e-6_f32);
        let ax = (d2 + 0.5_f32).floor() as u32;
        let mut c_ax = xlz;
        let mut c_p1 = xlx;
        let mut c_p2 = xly;
        if ax == 0u32 {
            c_ax = xlx;
            c_p1 = xly;
            c_p2 = xlz;
        } else if ax == 1u32 {
            c_ax = xly;
            c_p1 = xlz;
            c_p2 = xlx;
        }
        let r_perp = (c_p1 * c_p1 + c_p2 * c_p2).sqrt();
        let dr = r_perp - r_rad;
        let dz = c_ax.abs() - half_h;
        let mut n_ax = 0.0_f32;
        let mut n_p1 = 0.0_f32;
        let mut n_p2 = 0.0_f32;
        if dr > 0.0_f32 && dz > 0.0_f32 {
            let d = (dr * dr + dz * dz).sqrt().max(1.0e-12_f32);
            phi = d;
            if r_perp > 1.0e-8_f32 {
                n_p1 = (c_p1 / r_perp) * (dr / d);
                n_p2 = (c_p2 / r_perp) * (dr / d);
            }
            n_ax = sgn_f32(c_ax) * (dz / d);
        } else if dr > dz {
            phi = dr;
            if r_perp > 1.0e-8_f32 {
                n_p1 = c_p1 / r_perp;
                n_p2 = c_p2 / r_perp;
            } else {
                n_p1 = 1.0_f32;
            }
        } else {
            phi = dz;
            n_ax = sgn_f32(c_ax);
        }
        let mut nlx = n_p1;
        let mut nly = n_p2;
        let mut nlz = n_ax;
        if ax == 0u32 {
            nlx = n_ax;
            nly = n_p1;
            nlz = n_p2;
        } else if ax == 1u32 {
            nlx = n_p2;
            nly = n_ax;
            nlz = n_p1;
        }
        let (wnx, wny, wnz) = qrot_cube(qw, qx, qy, qz, nlx, nly, nlz);
        nx = wnx;
        ny = wny;
        nz = wnz;
    }

    (phi, nx, ny, nz)
}

/// Evaluates Augmented-Lagrangian / AVBD contact penalty + convex IRLS sliding friction force
/// & strictly SPD symmetric Hessian `[h00,h11,h22,h01,h02,h12]` from relative displacement `du`.
/// Returns `(fn_mag, d_pen, fcx, fcy, fcz)` where `fn_mag > 0` signals an active contact.
#[cube]
fn eval_contact_cube(
    dux: f32,
    duy: f32,
    duz: f32,
    phi: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    vsx: f32,
    vsy: f32,
    vsz: f32,
    margin: f32,
    k_c: f32,
    lambda_c: f32,
    mu_f: f32,
    h: f32,
    f_acc: &mut Array<f32>,
    h_acc: &mut Array<f32>,
) -> (f32, f32, f32, f32, f32) {
    let d_pen = margin - phi;
    let fn_raw = lambda_c + k_c * d_pen;
    let mut fn_out = 0.0_f32;
    let mut fcx = 0.0_f32;
    let mut fcy = 0.0_f32;
    let mut fcz = 0.0_f32;
    if fn_raw > 0.0_f32 {
        fn_out = fn_raw;
        fcx = fn_raw * nx;
        fcy = fn_raw * ny;
        fcz = fn_raw * nz;

        f_acc[0usize] += fcx;
        f_acc[1usize] += fcy;
        f_acc[2usize] += fcz;
        h_acc[0usize] += k_c * nx * nx;
        h_acc[1usize] += k_c * ny * ny;
        h_acc[2usize] += k_c * nz * nz;
        h_acc[3usize] += k_c * nx * ny;
        h_acc[4usize] += k_c * nx * nz;
        h_acc[5usize] += k_c * ny * nz;

        if mu_f > 0.0_f32 {
            let slx = dux - h * vsx;
            let sly = duy - h * vsy;
            let slz = duz - h * vsz;
            let du_n = slx * nx + sly * ny + slz * nz;
            let utx = slx - du_n * nx;
            let uty = sly - du_n * ny;
            let utz = slz - du_n * nz;
            let ut_norm = (utx * utx + uty * uty + utz * utz).sqrt();
            let eps_u = (1.0e-3_f32 * h).max(1.0e-9_f32);

            let t00 = 1.0_f32 - nx * nx;
            let t11 = 1.0_f32 - ny * ny;
            let t22 = 1.0_f32 - nz * nz;
            let t01 = -nx * ny;
            let t02 = -nx * nz;
            let t12 = -ny * nz;

            let mut f1_eff = 2.0_f32 / eps_u;
            if ut_norm < eps_u {
                f1_eff = 2.0_f32 / eps_u - ut_norm / (eps_u * eps_u);
            } else {
                f1_eff = 1.0_f32 / ut_norm;
            }
            // Exact convex Majorization-Minimization (IRLS) SPD tangent majorizer (Chen et al. 2024):
            // keeping full rank-2 tangent stiffness w_f * T prevents sliding overshoot when k_c >> m/h^2.
            let w_f = mu_f * fn_raw * f1_eff;
            let frx = w_f * utx;
            let fry = w_f * uty;
            let frz = w_f * utz;
            fcx -= frx;
            fcy -= fry;
            fcz -= frz;
            f_acc[0usize] -= frx;
            f_acc[1usize] -= fry;
            f_acc[2usize] -= frz;
            h_acc[0usize] += w_f * t00;
            h_acc[1usize] += w_f * t11;
            h_acc[2usize] += w_f * t22;
            h_acc[3usize] += w_f * t01;
            h_acc[4usize] += w_f * t02;
            h_acc[5usize] += w_f * t12;
        }
    }
    (fn_out, d_pen, fcx, fcy, fcz)
}

/// Computes exact closest-point parameters `(s, t) in [0, 1]^2` between segments `(p1, q1)` and
/// `(p2, q2)` with symmetric midpoint tie-breaking for parallel overlapping segments.
#[cube]
fn closest_seg_seg_cube(
    p1x: f32,
    p1y: f32,
    p1z: f32,
    q1x: f32,
    q1y: f32,
    q1z: f32,
    p2x: f32,
    p2y: f32,
    p2z: f32,
    q2x: f32,
    q2y: f32,
    q2z: f32,
) -> (f32, f32) {
    let d1x = q1x - p1x;
    let d1y = q1y - p1y;
    let d1z = q1z - p1z;
    let d2x = q2x - p2x;
    let d2y = q2y - p2y;
    let d2z = q2z - p2z;
    let rx = p1x - p2x;
    let ry = p1y - p2y;
    let rz = p1z - p2z;
    let a = d1x * d1x + d1y * d1y + d1z * d1z;
    let e = d2x * d2x + d2y * d2y + d2z * d2z;
    let f = d2x * rx + d2y * ry + d2z * rz;
    let eps = 1.0e-10_f32;

    let mut s = 0.0_f32;
    let mut t = 0.0_f32;
    if a <= eps && e <= eps {
        s = 0.0_f32;
        t = 0.0_f32;
    } else if a <= eps {
        s = 0.0_f32;
        t = (f / e).clamp(0.0_f32, 1.0_f32);
    } else {
        let c = d1x * rx + d1y * ry + d1z * rz;
        if e <= eps {
            t = 0.0_f32;
            s = (-c / a).clamp(0.0_f32, 1.0_f32);
        } else {
            let b = d1x * d2x + d1y * d2y + d1z * d2z;
            let denom = a * e - b * b;
            if denom > 1.0e-7_f32 * a * e {
                s = ((b * f - c * e) / denom).clamp(0.0_f32, 1.0_f32);
            } else {
                let s0 = (-c / a).clamp(0.0_f32, 1.0_f32);
                let s1 = ((b - c) / a).clamp(0.0_f32, 1.0_f32);
                s = 0.5_f32 * (s0 + s1);
            }
            let t_nom = b * s + f;
            if t_nom < 0.0_f32 {
                t = 0.0_f32;
                s = (-c / a).clamp(0.0_f32, 1.0_f32);
            } else if t_nom > e {
                t = 1.0_f32;
                s = ((b - c) / a).clamp(0.0_f32, 1.0_f32);
            } else {
                t = t_nom / e;
            }
        }
    }
    (s, t)
}

/// Solves symmetric $3\times 3$ `H dx = f` via modified `LDLT` (`h_sym = [h00,h11,h22,h01,h02,h12]`).
#[cube]
fn solve_3x3_ldlt_cube(h_sym: &Array<f32>, f: &Array<f32>) -> (f32, f32, f32) {
    let tr = (h_sym[0usize] + h_sym[1usize] + h_sym[2usize]) * 0.33333334_f32;
    let eps = 1.0e-7_f32 * tr.max(1.0e-12_f32);
    let d0 = h_sym[0usize].max(eps);
    let l10 = h_sym[3usize] / d0;
    let l20 = h_sym[4usize] / d0;
    let d1 = (h_sym[1usize] - d0 * l10 * l10).max(eps);
    let l21 = (h_sym[5usize] - d0 * l10 * l20) / d1;
    let d2 = (h_sym[2usize] - d0 * l20 * l20 - d1 * l21 * l21).max(eps);

    let y0 = f[0usize];
    let y1 = f[1usize] - l10 * y0;
    let y2 = f[2usize] - l20 * y0 - l21 * y1;

    let z0 = y0 / d0;
    let z1 = y1 / d1;
    let z2 = y2 / d2;

    let dx2 = z2;
    let dx1 = z1 - l21 * dx2;
    let dx0 = z0 - l10 * dx1 - l20 * dx2;
    (dx0, dx1, dx2)
}

#[cube(launch_unchecked)]
pub fn vbd_init_substep_kernel(
    du: &mut [f32],
    vert_state: &mut [f32],
    vert_static: &[f32],
    nv: u32,
    nc: u32,
    h: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    k_pen_base: f32,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(VBD_WORKGROUP) + UNIT_POS;
    if i_u32 >= nv {
        terminate!();
    }
    let i = i_u32 as usize;
    let nv_u = nv as usize;
    let i3 = i * 3usize;

    let off_vel = 0usize;
    let off_accel = 3usize * nv_u;
    let off_y_targ = 6usize * nv_u;
    let off_floor_k = 9usize * nv_u;
    let off_self_k = 11usize * nv_u;
    let off_col_dual = 12usize * nv_u;

    let vx = vert_state[off_vel + i3];
    let vy = vert_state[off_vel + i3 + 1usize];
    let vz = vert_state[off_vel + i3 + 2usize];
    let h2 = h * h;

    vert_state[off_y_targ + i3] = h * vx + h2 * gx;
    vert_state[off_y_targ + i3 + 1usize] = h * vy + h2 * gy;
    vert_state[off_y_targ + i3 + 2usize] = h * vz + h2 * gz;

    let pinned = vert_static[nv_u + i];
    if pinned < 0.5_f32 {
        let g_norm = (gx * gx + gy * gy + gz * gz).sqrt();
        let mut frac = 0.0_f32;
        if g_norm > 1.0e-9_f32 {
            let ax = vert_state[off_accel + i3];
            let ay = vert_state[off_accel + i3 + 1usize];
            let az = vert_state[off_accel + i3 + 2usize];
            frac = ((ax * gx + ay * gy + az * gz) / (g_norm * g_norm)).clamp(0.0_f32, 1.0_f32);
        }
        du[i3] = h * vx + h2 * frac * gx;
        du[i3 + 1usize] = h * vy + h2 * frac * gy;
        du[i3 + 2usize] = h * vz + h2 * frac * gz;
    } else {
        du[i3] = 0.0_f32;
        du[i3 + 1usize] = 0.0_f32;
        du[i3 + 2usize] = 0.0_f32;
    }

    let m_i = vert_static[i];
    let k_base = (10.0_f32 * m_i / h2).max(k_pen_base);
    let k_self_base = (25.0_f32 * m_i / h2).max(k_pen_base);
    if vert_state[off_floor_k + i] < k_base {
        vert_state[off_floor_k + i] = k_base;
    }
    if vert_state[off_self_k + i] < k_self_base {
        vert_state[off_self_k + i] = k_self_base;
    }
    let nc_u = nc as usize;
    let mut cid = 0usize;
    while cid < nc_u {
        let ck_idx = off_col_dual + (2usize * cid) * nv_u + i;
        if vert_state[ck_idx] < k_base {
            vert_state[ck_idx] = k_base;
        }
        cid += 1usize;
    }
}

#[cube(launch_unchecked)]
pub fn vbd_prep_tets_kernel(
    pos: &[f32],
    topo_u32: &[u32],
    elem_f32: &mut [f32],
    nv: u32,
    nt: u32,
    off_t_verts: u32,
    off_t_rest: u32,
    off_t_cprev: u32,
) {
    let tid_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(VBD_WORKGROUP) + UNIT_POS;
    if tid_u32 >= nt {
        terminate!();
    }
    let tid = tid_u32 as usize;
    let nv_u = nv as usize;
    let tv_base = (off_t_verts as usize) + tid * 4usize;
    let v0 = topo_u32[tv_base] as usize;
    let v1 = topo_u32[tv_base + 1usize] as usize;
    let v2 = topo_u32[tv_base + 2usize] as usize;
    let v3 = topo_u32[tv_base + 3usize] as usize;

    let tr_base = (off_t_rest as usize) + tid * 10usize;
    let g1x = elem_f32[tr_base + 1usize];
    let g1y = elem_f32[tr_base + 2usize];
    let g1z = elem_f32[tr_base + 3usize];
    let g2x = elem_f32[tr_base + 4usize];
    let g2y = elem_f32[tr_base + 5usize];
    let g2z = elem_f32[tr_base + 6usize];
    let g3x = elem_f32[tr_base + 7usize];
    let g3y = elem_f32[tr_base + 8usize];
    let g3z = elem_f32[tr_base + 9usize];

    let (dx10x, dx10y, dx10z) = diff_pos_base_cube(pos, v1, v0, nv_u);
    let (dx20x, dx20y, dx20z) = diff_pos_base_cube(pos, v2, v0, nv_u);
    let (dx30x, dx30y, dx30z) = diff_pos_base_cube(pos, v3, v0, nv_u);

    let f00 = dx10x * g1x + dx20x * g2x + dx30x * g3x;
    let f01 = dx10x * g1y + dx20x * g2y + dx30x * g3y;
    let f02 = dx10x * g1z + dx20x * g2z + dx30x * g3z;
    let f10 = dx10y * g1x + dx20y * g2x + dx30y * g3x;
    let f11 = dx10y * g1y + dx20y * g2y + dx30y * g3y;
    let f12 = dx10y * g1z + dx20y * g2z + dx30y * g3z;
    let f20 = dx10z * g1x + dx20z * g2x + dx30z * g3x;
    let f21 = dx10z * g1y + dx20z * g2y + dx30z * g3y;
    let f22 = dx10z * g1z + dx20z * g2z + dx30z * g3z;

    let cp_base = (off_t_cprev as usize) + tid * 6usize;
    elem_f32[cp_base] = f00 * f00 + f10 * f10 + f20 * f20;
    elem_f32[cp_base + 1usize] = f01 * f01 + f11 * f11 + f21 * f21;
    elem_f32[cp_base + 2usize] = f02 * f02 + f12 * f12 + f22 * f22;
    elem_f32[cp_base + 3usize] = f00 * f01 + f10 * f11 + f20 * f21;
    elem_f32[cp_base + 4usize] = f00 * f02 + f10 * f12 + f20 * f22;
    elem_f32[cp_base + 5usize] = f01 * f02 + f11 * f12 + f21 * f22;
}

#[cube(launch_unchecked)]
pub fn vbd_color_step_kernel(
    du: &mut [f32],
    pos: &[f32],
    vert_state: &[f32],
    vert_static: &[f32],
    topo_u32: &[u32],
    elem_f32: &[f32],
    colliders: &[f32],
    sc_u32: &[u32],
    c_start: u32,
    c_count: u32,
    nv: u32,
    nc: u32,
    off_v_edge_list: u32,
    off_e_verts: u32,
    off_v_bend_off: u32,
    off_v_bend_list: u32,
    off_b_verts: u32,
    off_v_tet_off: u32,
    off_v_tet_list: u32,
    off_t_verts: u32,
    off_v_rod_off: u32,
    off_v_rod_list: u32,
    off_r_verts: u32,
    off_b_props: u32,
    off_t_rest: u32,
    off_t_cprev: u32,
    off_r_props: u32,
    off_sc_list: u32,
    off_sc_pairs: u32,
    h: f32,
    mu: f32,
    lam_nh: f32,
    damping: f32,
    friction: f32,
    fz_hi: f32,
    fz_lo: f32,
    margin: f32,
    d_hat: f32,
    #[comptime] has_edges: bool,
    #[comptime] has_bends: bool,
    #[comptime] has_tets: bool,
    #[comptime] tet_cache_len: usize,
    #[comptime] has_rods: bool,
    #[comptime] has_floor: bool,
    #[comptime] has_self_collision: bool,
) {
    let tid = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(VBD_WORKGROUP) + UNIT_POS;
    if tid >= c_count {
        terminate!();
    }
    let i = topo_u32[(c_start + tid) as usize] as usize;
    let nv_u = nv as usize;
    if vert_static[nv_u + i] >= 0.5_f32 {
        terminate!();
    }

    let i3 = i * 3usize;
    let lo_off = 3usize * nv_u;
    let off_y_targ = 6usize * nv_u;
    let off_floor_k = 9usize * nv_u;
    let off_floor_lam = 10usize * nv_u;
    let off_self_k = 11usize * nv_u;
    let off_col_dual = 12usize * nv_u;

    let dux = du[i3];
    let duy = du[i3 + 1usize];
    let duz = du[i3 + 2usize];
    let du_ro = du.slice(0usize, du.len());
    let phix = pos[i3];
    let phiy = pos[i3 + 1usize];
    let phiz = pos[i3 + 2usize];
    let plox = pos[lo_off + i3];
    let ploy = pos[lo_off + i3 + 1usize];
    let ploz = pos[lo_off + i3 + 2usize];

    let m_i = vert_static[i];
    let h2 = h * h;
    let m_h2 = m_i / h2;
    let damp_h = damping / h;

    let mut f_acc = Array::<f32>::new(3usize);
    f_acc[0usize] = -m_h2 * (dux - vert_state[off_y_targ + i3]);
    f_acc[1usize] = -m_h2 * (duy - vert_state[off_y_targ + i3 + 1usize]);
    f_acc[2usize] = -m_h2 * (duz - vert_state[off_y_targ + i3 + 2usize]);

    let mut h_acc = Array::<f32>::new(6usize);
    h_acc[0usize] = m_h2;
    h_acc[1usize] = m_h2;
    h_acc[2usize] = m_h2;
    h_acc[3usize] = 0.0_f32;
    h_acc[4usize] = 0.0_f32;
    h_acc[5usize] = 0.0_f32;

    // 1. Stretch springs
    if comptime!(has_edges) {
        let e_beg = topo_u32[i] as usize;
        let e_end = topo_u32[i + 1usize] as usize;
        let mut idx = e_beg;
        while idx < e_end {
            let packed = topo_u32[(off_v_edge_list as usize) + idx];
            let eid = (packed >> 1u32) as usize;
            let slot = packed & 1u32;
            let ev_base = (off_e_verts as usize) + eid * 2usize;
            let mut other = topo_u32[ev_base] as usize;
            if slot == 0u32 {
                other = topo_u32[ev_base + 1usize] as usize;
            }
            let o3 = other * 3usize;
            let ep_base = eid * 2usize;
            let l0 = elem_f32[ep_base];
            let ks = elem_f32[ep_base + 1usize];

            let (dx, dy, dz) = diff_pos_cube(pos, du_ro, i, other, nv_u);
            let l = (dx * dx + dy * dy + dz * dz).sqrt();
            if l > 1.0e-10_f32 {
                let inv_l = 1.0_f32 / l;
                let nx = dx * inv_l;
                let ny = dy * inv_l;
                let nz = dz * inv_l;
                let dl = l - l0;
                f_acc[0usize] -= ks * dl * nx;
                f_acc[1usize] -= ks * dl * ny;
                f_acc[2usize] -= ks * dl * nz;

                let cp = (1.0_f32 - l0 * inv_l).max(0.0_f32);
                let h00 = ks * (nx * nx + cp * (1.0_f32 - nx * nx));
                let h11 = ks * (ny * ny + cp * (1.0_f32 - ny * ny));
                let h22 = ks * (nz * nz + cp * (1.0_f32 - nz * nz));
                let h01 = ks * (1.0_f32 - cp) * nx * ny;
                let h02 = ks * (1.0_f32 - cp) * nx * nz;
                let h12 = ks * (1.0_f32 - cp) * ny * nz;

                let scale_h = 1.0_f32 + damp_h;
                h_acc[0usize] += scale_h * h00;
                h_acc[1usize] += scale_h * h11;
                h_acc[2usize] += scale_h * h22;
                h_acc[3usize] += scale_h * h01;
                h_acc[4usize] += scale_h * h02;
                h_acc[5usize] += scale_h * h12;

                if damping > 0.0_f32 {
                    let dvx = dux - du[o3];
                    let dvy = duy - du[o3 + 1usize];
                    let dvz = duz - du[o3 + 2usize];
                    f_acc[0usize] -= damp_h * (h00 * dvx + h01 * dvy + h02 * dvz);
                    f_acc[1usize] -= damp_h * (h01 * dvx + h11 * dvy + h12 * dvz);
                    f_acc[2usize] -= damp_h * (h02 * dvx + h12 * dvy + h22 * dvz);
                }
            }
            idx += 1usize;
        }
    }

    // 2. Cloth dihedral bending
    if comptime!(has_bends) {
        let b_beg = topo_u32[(off_v_bend_off as usize) + i] as usize;
        let b_end = topo_u32[(off_v_bend_off as usize) + i + 1usize] as usize;
        let mut idx = b_beg;
        while idx < b_end {
            let packed = topo_u32[(off_v_bend_list as usize) + idx];
            let bid = (packed >> 2u32) as usize;
            let slot = packed & 3u32;
            let bp_base = (off_b_props as usize) + bid * 2usize;
            let theta0 = elem_f32[bp_base];
            let kb = elem_f32[bp_base + 1usize];
            if kb > 0.0_f32 {
                let bv_base = (off_b_verts as usize) + bid * 4usize;
                let v0 = topo_u32[bv_base] as usize;
                let v1 = topo_u32[bv_base + 1usize] as usize;
                let v2 = topo_u32[bv_base + 2usize] as usize;
                let v3 = topo_u32[bv_base + 3usize] as usize;

                let (ex, ey, ez) = diff_pos_cube(pos, du_ro, v1, v0, nv_u);
                let e_len = (ex * ex + ey * ey + ez * ez).sqrt();
                if e_len > 1.0e-9_f32 {
                    let inv_e = 1.0_f32 / e_len;
                    let ehx = ex * inv_e;
                    let ehy = ey * inv_e;
                    let ehz = ez * inv_e;

                    let (e02x, e02y, e02z) = diff_pos_cube(pos, du_ro, v2, v0, nv_u);
                    let (e03x, e03y, e03z) = diff_pos_cube(pos, du_ro, v3, v0, nv_u);
                    let (e12x, e12y, e12z) = diff_pos_cube(pos, du_ro, v2, v1, nv_u);
                    let (e13x, e13y, e13z) = diff_pos_cube(pos, du_ro, v3, v1, nv_u);

                    let n1x = ey * e02z - ez * e02y;
                    let n1y = ez * e02x - ex * e02z;
                    let n1z = ex * e02y - ey * e02x;
                    let n2x = e03y * ez - e03z * ey;
                    let n2y = e03z * ex - e03x * ez;
                    let n2z = e03x * ey - e03y * ex;
                    let n1_l2 = n1x * n1x + n1y * n1y + n1z * n1z;
                    let n2_l2 = n2x * n2x + n2y * n2y + n2z * n2z;
                    if n1_l2 > 1.0e-18_f32 && n2_l2 > 1.0e-18_f32 {
                        let n1_l = n1_l2.sqrt();
                        let n2_l = n2_l2.sqrt();
                        let inv_n1 = 1.0_f32 / n1_l;
                        let inv_n2 = 1.0_f32 / n2_l;
                        let n1hx = n1x * inv_n1;
                        let n1hy = n1y * inv_n1;
                        let n1hz = n1z * inv_n1;
                        let n2hx = n2x * inv_n2;
                        let n2hy = n2y * inv_n2;
                        let n2hz = n2z * inv_n2;

                        let cos_t = (n1hx * n2hx + n1hy * n2hy + n1hz * n2hz).clamp(-1.0_f32, 1.0_f32);
                        let cx = n2hy * n1hz - n2hz * n1hy;
                        let cy = n2hz * n1hx - n2hx * n1hz;
                        let cz = n2hx * n1hy - n2hy * n1hx;
                        let sin_t = cx * ehx + cy * ehy + cz * ehz;
                        let mut theta = 0.0_f32;
                        if sin_t.abs() + cos_t.abs() > 1.0e-12_f32 {
                            theta = sin_t.atan2(cos_t);
                        }

                        let f2 = e_len / n1_l2;
                        let f3 = e_len / n2_l2;
                        let u2x = n1x * f2;
                        let u2y = n1y * f2;
                        let u2z = n1z * f2;
                        let u3x = n2x * f3;
                        let u3y = n2y * f3;
                        let u3z = n2z * f3;
                        let c01 = (e12x * ehx + e12y * ehy + e12z * ehz) * inv_n1;
                        let c02 = (e13x * ehx + e13y * ehy + e13z * ehz) * inv_n2;
                        let u0x = c01 * n1hx + c02 * n2hx;
                        let u0y = c01 * n1hy + c02 * n2hy;
                        let u0z = c01 * n1hz + c02 * n2hz;
                        let c11 = -(e02x * ehx + e02y * ehy + e02z * ehz) * inv_n1;
                        let c12 = -(e03x * ehx + e03y * ehy + e03z * ehz) * inv_n2;
                        let u1x = c11 * n1hx + c12 * n2hx;
                        let u1y = c11 * n1hy + c12 * n2hy;
                        let u1z = c11 * n1hz + c12 * n2hz;

                        let mut ux = u3x;
                        let mut uy = u3y;
                        let mut uz = u3z;
                        if slot == 0u32 {
                            ux = u0x;
                            uy = u0y;
                            uz = u0z;
                        } else if slot == 1u32 {
                            ux = u1x;
                            uy = u1y;
                            uz = u1z;
                        } else if slot == 2u32 {
                            ux = u2x;
                            uy = u2y;
                            uz = u2z;
                        }

                        let mut dth_damp = 0.0_f32;
                        if damping > 0.0_f32 {
                            let dx0x = du[v0 * 3usize];
                            let dx0y = du[v0 * 3usize + 1usize];
                            let dx0z = du[v0 * 3usize + 2usize];
                            let dx1x = du[v1 * 3usize];
                            let dx1y = du[v1 * 3usize + 1usize];
                            let dx1z = du[v1 * 3usize + 2usize];
                            let dx2x = du[v2 * 3usize];
                            let dx2y = du[v2 * 3usize + 1usize];
                            let dx2z = du[v2 * 3usize + 2usize];
                            let dx3x = du[v3 * 3usize];
                            let dx3y = du[v3 * 3usize + 1usize];
                            let dx3z = du[v3 * 3usize + 2usize];
                            dth_damp = (u0x * dx0x + u0y * dx0y + u0z * dx0z)
                                + (u1x * dx1x + u1y * dx1y + u1z * dx1z)
                                + (u2x * dx2x + u2y * dx2y + u2z * dx2z)
                                + (u3x * dx3x + u3y * dx3y + u3z * dx3z);
                        }

                        let dtheta = theta - theta0;
                        let cf = kb * (dtheta + damp_h * dth_damp);
                        let ch = kb * (1.0_f32 + damp_h);
                        f_acc[0usize] -= cf * ux;
                        f_acc[1usize] -= cf * uy;
                        f_acc[2usize] -= cf * uz;
                        h_acc[0usize] += ch * ux * ux;
                        h_acc[1usize] += ch * uy * uy;
                        h_acc[2usize] += ch * uz * uz;
                        h_acc[3usize] += ch * ux * uy;
                        h_acc[4usize] += ch * ux * uz;
                        h_acc[5usize] += ch * uy * uz;
                    }
                }
            }
            idx += 1usize;
        }
    }

    // 3. SoftTet Stable Neo-Hookean (caches up to 24 barrier entries to skip second pass)
    let mut tet_cache = Array::<f32>::new(tet_cache_len);
    let mut tet_count = 0usize;
    if comptime!(has_tets) {
        let t_beg = topo_u32[(off_v_tet_off as usize) + i] as usize;
        let t_end = topo_u32[(off_v_tet_off as usize) + i + 1usize] as usize;
        let mut idx = t_beg;
        while idx < t_end {
            let packed = topo_u32[(off_v_tet_list as usize) + idx];
            let tid_e = (packed >> 2u32) as usize;
            let slot = packed & 3u32;

            let tv_base = (off_t_verts as usize) + tid_e * 4usize;
            let v0 = topo_u32[tv_base] as usize;
            let v1 = topo_u32[tv_base + 1usize] as usize;
            let v2 = topo_u32[tv_base + 2usize] as usize;
            let v3 = topo_u32[tv_base + 3usize] as usize;

            let tr_base = (off_t_rest as usize) + tid_e * 10usize;
            let v_rest = elem_f32[tr_base];
            let g1x = elem_f32[tr_base + 1usize];
            let g1y = elem_f32[tr_base + 2usize];
            let g1z = elem_f32[tr_base + 3usize];
            let g2x = elem_f32[tr_base + 4usize];
            let g2y = elem_f32[tr_base + 5usize];
            let g2z = elem_f32[tr_base + 6usize];
            let g3x = elem_f32[tr_base + 7usize];
            let g3y = elem_f32[tr_base + 8usize];
            let g3z = elem_f32[tr_base + 9usize];
            let g0x = -(g1x + g2x + g3x);
            let g0y = -(g1y + g2y + g3y);
            let g0z = -(g1z + g2z + g3z);

            let (dx10x, dx10y, dx10z) = diff_pos_cube(pos, du_ro, v1, v0, nv_u);
            let (dx20x, dx20y, dx20z) = diff_pos_cube(pos, du_ro, v2, v0, nv_u);
            let (dx30x, dx30y, dx30z) = diff_pos_cube(pos, du_ro, v3, v0, nv_u);

            let f00 = dx10x * g1x + dx20x * g2x + dx30x * g3x;
            let f01 = dx10x * g1y + dx20x * g2y + dx30x * g3y;
            let f02 = dx10x * g1z + dx20x * g2z + dx30x * g3z;
            let f10 = dx10y * g1x + dx20y * g2x + dx30y * g3x;
            let f11 = dx10y * g1y + dx20y * g2y + dx30y * g3y;
            let f12 = dx10y * g1z + dx20y * g2z + dx30y * g3z;
            let f20 = dx10z * g1x + dx20z * g2x + dx30z * g3x;
            let f21 = dx10z * g1y + dx20z * g2y + dx30z * g3y;
            let f22 = dx10z * g1z + dx20z * g2z + dx30z * g3z;

            let c00 = f11 * f22 - f21 * f12;
            let c10 = f21 * f02 - f01 * f22;
            let c20 = f01 * f12 - f11 * f02;
            let c01 = f12 * f20 - f22 * f10;
            let c11 = f22 * f00 - f02 * f20;
            let c21 = f02 * f10 - f12 * f00;
            let c02 = f10 * f21 - f20 * f11;
            let c12 = f20 * f01 - f00 * f21;
            let c22 = f00 * f11 - f10 * f01;

            let j_det = f00 * c00 + f10 * c10 + f20 * c20;
            let cj = lam_nh * (j_det - 1.0_f32) - mu;

            let mut gsx = g3x;
            let mut gsy = g3y;
            let mut gsz = g3z;
            if slot == 0u32 {
                gsx = g0x;
                gsy = g0y;
                gsz = g0z;
            } else if slot == 1u32 {
                gsx = g1x;
                gsy = g1y;
                gsz = g1z;
            } else if slot == 2u32 {
                gsx = g2x;
                gsy = g2y;
                gsz = g2z;
            }

            let p00 = mu * f00 + cj * c00;
            let p01 = mu * f01 + cj * c01;
            let p02 = mu * f02 + cj * c02;
            let p10 = mu * f10 + cj * c10;
            let p11 = mu * f11 + cj * c11;
            let p12 = mu * f12 + cj * c12;
            let p20 = mu * f20 + cj * c20;
            let p21 = mu * f21 + cj * c21;
            let p22 = mu * f22 + cj * c22;

            f_acc[0usize] -= v_rest * (p00 * gsx + p01 * gsy + p02 * gsz);
            f_acc[1usize] -= v_rest * (p10 * gsx + p11 * gsy + p12 * gsz);
            f_acc[2usize] -= v_rest * (p20 * gsx + p21 * gsy + p22 * gsz);

            let wx = c00 * gsx + c01 * gsy + c02 * gsz;
            let wy = c10 * gsx + c11 * gsy + c12 * gsz;
            let wz = c20 * gsx + c21 * gsy + c22 * gsz;
            if tet_count < 24usize {
                let cb = tet_count * 4usize;
                tet_cache[cb] = j_det;
                tet_cache[cb + 1usize] = wx;
                tet_cache[cb + 2usize] = wy;
                tet_cache[cb + 3usize] = wz;
            }
            tet_count += 1usize;

            let g2 = gsx * gsx + gsy * gsy + gsz * gsz;
            h_acc[0usize] += v_rest * (mu * g2 + lam_nh * wx * wx);
            h_acc[1usize] += v_rest * (mu * g2 + lam_nh * wy * wy);
            h_acc[2usize] += v_rest * (mu * g2 + lam_nh * wz * wz);
            h_acc[3usize] += v_rest * lam_nh * wx * wy;
            h_acc[4usize] += v_rest * lam_nh * wx * wz;
            h_acc[5usize] += v_rest * lam_nh * wy * wz;

            if damping > 0.0_f32 {
                let cp_base = (off_t_cprev as usize) + tid_e * 6usize;
                let de00 = 0.5_f32 * ((f00 * f00 + f10 * f10 + f20 * f20) - elem_f32[cp_base]);
                let de11 = 0.5_f32 * ((f01 * f01 + f11 * f11 + f21 * f21) - elem_f32[cp_base + 1usize]);
                let de22 = 0.5_f32 * ((f02 * f02 + f12 * f12 + f22 * f22) - elem_f32[cp_base + 2usize]);
                let de01 = 0.5_f32 * ((f00 * f01 + f10 * f11 + f20 * f21) - elem_f32[cp_base + 3usize]);
                let de02 = 0.5_f32 * ((f00 * f02 + f10 * f12 + f20 * f22) - elem_f32[cp_base + 4usize]);
                let de12 = 0.5_f32 * ((f01 * f02 + f11 * f12 + f21 * f22) - elem_f32[cp_base + 5usize]);
                let tr_de = de00 + de11 + de22;
                let s00 = 2.0_f32 * mu * de00 + lam_nh * tr_de;
                let s11 = 2.0_f32 * mu * de11 + lam_nh * tr_de;
                let s22 = 2.0_f32 * mu * de22 + lam_nh * tr_de;
                let s01 = 2.0_f32 * mu * de01;
                let s02 = 2.0_f32 * mu * de02;
                let s12 = 2.0_f32 * mu * de12;

                let sgx = s00 * gsx + s01 * gsy + s02 * gsz;
                let sgy = s01 * gsx + s11 * gsy + s12 * gsz;
                let sgz = s02 * gsx + s12 * gsy + s22 * gsz;
                let dh_v = v_rest * damp_h;

                f_acc[0usize] -= dh_v * (f00 * sgx + f01 * sgy + f02 * sgz);
                f_acc[1usize] -= dh_v * (f10 * sgx + f11 * sgy + f12 * sgz);
                f_acc[2usize] -= dh_v * (f20 * sgx + f21 * sgy + f22 * sgz);

                let fgx = f00 * gsx + f01 * gsy + f02 * gsz;
                let fgy = f10 * gsx + f11 * gsy + f12 * gsz;
                let fgz = f20 * gsx + f21 * gsy + f22 * gsz;
                let s0g = (gsx * sgx + gsy * sgy + gsz * sgz).max(0.0_f32);
                let fft00 = f00 * f00 + f01 * f01 + f02 * f02;
                let fft11 = f10 * f10 + f11 * f11 + f12 * f12;
                let fft22 = f20 * f20 + f21 * f21 + f22 * f22;
                let fft01 = f00 * f10 + f01 * f11 + f02 * f12;
                let fft02 = f00 * f20 + f01 * f21 + f02 * f22;
                let fft12 = f10 * f20 + f11 * f21 + f12 * f22;
                let mul = mu + lam_nh;
                let mg2 = mu * g2;

                h_acc[0usize] += dh_v * (mg2 * fft00 + mul * fgx * fgx + s0g);
                h_acc[1usize] += dh_v * (mg2 * fft11 + mul * fgy * fgy + s0g);
                h_acc[2usize] += dh_v * (mg2 * fft22 + mul * fgz * fgz + s0g);
                h_acc[3usize] += dh_v * (mg2 * fft01 + mul * fgx * fgy);
                h_acc[4usize] += dh_v * (mg2 * fft02 + mul * fgx * fgz);
                h_acc[5usize] += dh_v * (mg2 * fft12 + mul * fgy * fgz);
            }

            idx += 1usize;
        }
    }

    // 4. CableRod curvature bending
    if comptime!(has_rods) {
        let r_beg = topo_u32[(off_v_rod_off as usize) + i] as usize;
        let r_end = topo_u32[(off_v_rod_off as usize) + i + 1usize] as usize;
        let mut idx = r_beg;
        while idx < r_end {
            let packed = topo_u32[(off_v_rod_list as usize) + idx];
            let rid = (packed >> 2u32) as usize;
            let slot = packed & 3u32;
            let kb = elem_f32[(off_r_props as usize) + rid];
            if kb > 0.0_f32 {
                let rv_base = (off_r_verts as usize) + rid * 3usize;
                let vm = topo_u32[rv_base] as usize;
                let vi = topo_u32[rv_base + 1usize] as usize;
                let vp = topo_u32[rv_base + 2usize] as usize;

                let (e1x, e1y, e1z) = diff_pos_cube(pos, du_ro, vi, vm, nv_u);
                let (e2x, e2y, e2z) = diff_pos_cube(pos, du_ro, vp, vi, nv_u);
                let l1 = (e1x * e1x + e1y * e1y + e1z * e1z).sqrt();
                let l2 = (e2x * e2x + e2y * e2y + e2z * e2z).sqrt();
                if l1 > 1.0e-10_f32 && l2 > 1.0e-10_f32 {
                    let il1 = 1.0_f32 / l1;
                    let il2 = 1.0_f32 / l2;
                    let t1x = e1x * il1;
                    let t1y = e1y * il1;
                    let t1z = e1z * il1;
                    let t2x = e2x * il2;
                    let t2y = e2y * il2;
                    let t2z = e2z * il2;
                    let rx = t2x - t1x;
                    let ry = t2y - t1y;
                    let rz = t2z - t1z;

                    let jm00 = (1.0_f32 - t1x * t1x) * il1;
                    let jm11 = (1.0_f32 - t1y * t1y) * il1;
                    let jm22 = (1.0_f32 - t1z * t1z) * il1;
                    let jm01 = (-t1x * t1y) * il1;
                    let jm02 = (-t1x * t1z) * il1;
                    let jm12 = (-t1y * t1z) * il1;

                    let jp00 = (1.0_f32 - t2x * t2x) * il2;
                    let jp11 = (1.0_f32 - t2y * t2y) * il2;
                    let jp22 = (1.0_f32 - t2z * t2z) * il2;
                    let jp01 = (-t2x * t2y) * il2;
                    let jp02 = (-t2x * t2z) * il2;
                    let jp12 = (-t2y * t2z) * il2;

                    let mut j00 = -(jm00 + jp00);
                    let mut j11 = -(jm11 + jp11);
                    let mut j22 = -(jm22 + jp22);
                    let mut j01 = -(jm01 + jp01);
                    let mut j02 = -(jm02 + jp02);
                    let mut j12 = -(jm12 + jp12);
                    if slot == 0u32 {
                        j00 = jm00;
                        j11 = jm11;
                        j22 = jm22;
                        j01 = jm01;
                        j02 = jm02;
                        j12 = jm12;
                    } else if slot == 2u32 {
                        j00 = jp00;
                        j11 = jp11;
                        j22 = jp22;
                        j01 = jp01;
                        j02 = jp02;
                        j12 = jp12;
                    }

                    let mut drx = 0.0_f32;
                    let mut dry = 0.0_f32;
                    let mut drz = 0.0_f32;
                    if damping > 0.0_f32 {
                        let dxmx = du[vm * 3usize];
                        let dxmy = du[vm * 3usize + 1usize];
                        let dxmz = du[vm * 3usize + 2usize];
                        let dxix = du[vi * 3usize];
                        let dxiy = du[vi * 3usize + 1usize];
                        let dxiz = du[vi * 3usize + 2usize];
                        let dxpx = du[vp * 3usize];
                        let dxpy = du[vp * 3usize + 1usize];
                        let dxpz = du[vp * 3usize + 2usize];

                        let ji00 = -(jm00 + jp00);
                        let ji11 = -(jm11 + jp11);
                        let ji22 = -(jm22 + jp22);
                        let ji01 = -(jm01 + jp01);
                        let ji02 = -(jm02 + jp02);
                        let ji12 = -(jm12 + jp12);

                        drx = (jm00 * dxmx + jm01 * dxmy + jm02 * dxmz)
                            + (ji00 * dxix + ji01 * dxiy + ji02 * dxiz)
                            + (jp00 * dxpx + jp01 * dxpy + jp02 * dxpz);
                        dry = (jm01 * dxmx + jm11 * dxmy + jm12 * dxmz)
                            + (ji01 * dxix + ji11 * dxiy + ji12 * dxiz)
                            + (jp01 * dxpx + jp11 * dxpy + jp12 * dxpz);
                        drz = (jm02 * dxmx + jm12 * dxmy + jm22 * dxmz)
                            + (ji02 * dxix + ji12 * dxiy + ji22 * dxiz)
                            + (jp02 * dxpx + jp12 * dxpy + jp22 * dxpz);
                    }

                    let r_eff_x = rx + damp_h * drx;
                    let r_eff_y = ry + damp_h * dry;
                    let r_eff_z = rz + damp_h * drz;
                    f_acc[0usize] -= kb * (j00 * r_eff_x + j01 * r_eff_y + j02 * r_eff_z);
                    f_acc[1usize] -= kb * (j01 * r_eff_x + j11 * r_eff_y + j12 * r_eff_z);
                    f_acc[2usize] -= kb * (j02 * r_eff_x + j12 * r_eff_y + j22 * r_eff_z);

                    let ch = kb * (1.0_f32 + damp_h);
                    h_acc[0usize] += ch * (j00 * j00 + j01 * j01 + j02 * j02);
                    h_acc[1usize] += ch * (j01 * j01 + j11 * j11 + j12 * j12);
                    h_acc[2usize] += ch * (j02 * j02 + j12 * j12 + j22 * j22);
                    h_acc[3usize] += ch * (j00 * j01 + j01 * j11 + j02 * j12);
                    h_acc[4usize] += ch * (j00 * j02 + j01 * j12 + j02 * j22);
                    h_acc[5usize] += ch * (j01 * j02 + j11 * j12 + j12 * j22);
                }
            }
            idx += 1usize;
        }
    }

    // 5. Floor + per-collider Augmented-Lagrangian / AVBD rigid contact
    if comptime!(has_floor) {
        let phi_floor = ((phiz - fz_hi) + (ploz - fz_lo)) + duz;
        let fk = vert_state[off_floor_k + i];
        let flam = vert_state[off_floor_lam + i];
        let _ = eval_contact_cube(
            dux, duy, duz, phi_floor, 0.0_f32, 0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, margin, fk, flam, friction,
            h, &mut f_acc, &mut h_acc,
        );
    }

    let nc_u = nc as usize;
    let mut cid = 0usize;
    while cid < nc_u {
        let cb = cid * 24usize;
        let rx = ((phix - colliders[cb]) + (plox - colliders[cb + 18usize])) + dux;
        let ry = ((phiy - colliders[cb + 1usize]) + (ploy - colliders[cb + 19usize])) + duy;
        let rz = ((phiz - colliders[cb + 2usize]) + (ploz - colliders[cb + 20usize])) + duz;
        let (phi, cnx, cny, cnz) = collider_sdf_rel_cube(colliders, cid, rx, ry, rz);
        let ck_idx = off_col_dual + (2usize * cid) * nv_u + i;
        let kc = vert_state[ck_idx];
        let lam = vert_state[ck_idx + nv_u];
        if lam + kc * (margin - phi) > 0.0_f32 {
            let vx = colliders[cb + 7usize];
            let vy = colliders[cb + 8usize];
            let vz = colliders[cb + 9usize];
            let wx = colliders[cb + 10usize];
            let wy = colliders[cb + 11usize];
            let wz = colliders[cb + 12usize];
            let mu_c = colliders[cb + 17usize];
            let vsx = vx + (wy * rz - wz * ry);
            let vsy = vy + (wz * rx - wx * rz);
            let vsz = vz + (wx * ry - wy * rx);
            let mu_eff = 0.5_f32 * (friction + mu_c.max(0.0_f32));
            let _ = eval_contact_cube(
                dux, duy, duz, phi, cnx, cny, cnz, vsx, vsy, vsz, margin, kc, lam, mu_eff, h, &mut f_acc, &mut h_acc,
            );
        }
        cid += 1usize;
    }

    // 6. Spatial-hash self-collision (vertex-vertex & rod segment-segment, strictly SPD 3x3 Hessian)
    if comptime!(has_self_collision) {
        let sc_beg = sc_u32[i] as usize;
        let sc_end = sc_u32[i + 1usize] as usize;
        let eps_u = (1.0e-3_f32 * h).max(1.0e-9_f32);
        let mut sc_idx = sc_beg;
        while sc_idx < sc_end {
            let packed = sc_u32[(off_sc_list as usize) + sc_idx];
            let pid = (packed >> 3u32) as usize;
            let kind_bit = (packed >> 2u32) & 1u32;
            let slot = packed & 3u32;
            let pb = (off_sc_pairs as usize) + pid * 5usize;
            let v0 = sc_u32[pb] as usize;
            let v1 = sc_u32[pb + 1usize] as usize;
            let v2 = sc_u32[pb + 2usize] as usize;
            let v3 = sc_u32[pb + 3usize] as usize;
            let sc_mult_raw = sc_u32[pb + 4usize];

            if kind_bit == 0u32 {
                let mut other = v0;
                if slot == 0u32 {
                    other = v1;
                }
                let o3 = other * 3usize;
                let (rx, ry, rz) = diff_pos_cube(pos, du_ro, i, other, nv_u);
                let dist = (rx * rx + ry * ry + rz * rz).sqrt();
                let d_pen = d_hat - dist;
                if d_pen > 0.0_f32 {
                    let mut nx = 0.0_f32;
                    let mut ny = 0.0_f32;
                    let mut nz = 1.0_f32;
                    if dist > 1.0e-8_f32 {
                        let inv_d = 1.0_f32 / dist;
                        nx = rx * inv_d;
                        ny = ry * inv_d;
                        nz = rz * inv_d;
                    }
                    let mut hs_u = sc_mult_raw & 15u32;
                    if hs_u == 0u32 {
                        hs_u = 1u32;
                    }
                    let h_scale = hs_u as f32;
                    let k_s = vert_state[off_self_k + i].max(vert_state[off_self_k + other]);
                    let fn_mag = k_s * d_pen;
                    f_acc[0usize] += fn_mag * nx;
                    f_acc[1usize] += fn_mag * ny;
                    f_acc[2usize] += fn_mag * nz;
                    let kh = h_scale * k_s;
                    h_acc[0usize] += kh * nx * nx;
                    h_acc[1usize] += kh * ny * ny;
                    h_acc[2usize] += kh * nz * nz;
                    h_acc[3usize] += kh * nx * ny;
                    h_acc[4usize] += kh * nx * nz;
                    h_acc[5usize] += kh * ny * nz;

                    if friction > 0.0_f32 {
                        let rdux = dux - du[o3];
                        let rduy = duy - du[o3 + 1usize];
                        let rduz = duz - du[o3 + 2usize];
                        let du_n = rdux * nx + rduy * ny + rduz * nz;
                        let utx = rdux - du_n * nx;
                        let uty = rduy - du_n * ny;
                        let utz = rduz - du_n * nz;
                        let ut_norm = (utx * utx + uty * uty + utz * utz).sqrt();
                        let mut f1_eff = 2.0_f32 / eps_u;
                        if ut_norm < eps_u {
                            f1_eff = 2.0_f32 / eps_u - ut_norm / (eps_u * eps_u);
                        } else {
                            f1_eff = 1.0_f32 / ut_norm;
                        }
                        let w_f = friction * fn_mag * f1_eff;
                        f_acc[0usize] -= w_f * utx;
                        f_acc[1usize] -= w_f * uty;
                        f_acc[2usize] -= w_f * utz;
                        let wh = h_scale * w_f;
                        h_acc[0usize] += wh * (1.0_f32 - nx * nx);
                        h_acc[1usize] += wh * (1.0_f32 - ny * ny);
                        h_acc[2usize] += wh * (1.0_f32 - nz * nz);
                        h_acc[3usize] += wh * (-nx * ny);
                        h_acc[4usize] += wh * (-nx * nz);
                        h_acc[5usize] += wh * (-ny * nz);
                    }
                }
            } else {
                let (e1x, e1y, e1z) = diff_pos_cube(pos, du_ro, v1, v0, nv_u);
                let (e20x, e20y, e20z) = diff_pos_cube(pos, du_ro, v2, v0, nv_u);
                let (e30x, e30y, e30z) = diff_pos_cube(pos, du_ro, v3, v0, nv_u);
                let (s_p, t_p) =
                    closest_seg_seg_cube(0.0_f32, 0.0_f32, 0.0_f32, e1x, e1y, e1z, e20x, e20y, e20z, e30x, e30y, e30z);
                let om_s = 1.0_f32 - s_p;
                let om_t = 1.0_f32 - t_p;
                let rx = s_p * e1x - (om_t * e20x + t_p * e30x);
                let ry = s_p * e1y - (om_t * e20y + t_p * e30y);
                let rz = s_p * e1z - (om_t * e20z + t_p * e30z);
                let dist = (rx * rx + ry * ry + rz * rz).sqrt();
                let d_pen = d_hat - dist;
                if d_pen > 0.0_f32 {
                    let mut nx = 0.0_f32;
                    let mut ny = 0.0_f32;
                    let mut nz = 1.0_f32;
                    if dist > 1.0e-8_f32 {
                        let inv_d = 1.0_f32 / dist;
                        nx = rx * inv_d;
                        ny = ry * inv_d;
                        nz = rz * inv_d;
                    }
                    let mut alpha_s = -t_p;
                    if slot == 0u32 {
                        alpha_s = om_s;
                    } else if slot == 1u32 {
                        alpha_s = s_p;
                    } else if slot == 2u32 {
                        alpha_s = -om_t;
                    }
                    if alpha_s.abs() > 1.0e-8_f32 {
                        let shift = slot * 4u32;
                        let mut hs_u = (sc_mult_raw >> shift) & 15u32;
                        if hs_u == 0u32 {
                            hs_u = 1u32;
                        }
                        let h_scale = hs_u as f32;
                        let k_s = vert_state[off_self_k + v0]
                            .max(vert_state[off_self_k + v1])
                            .max(vert_state[off_self_k + v2])
                            .max(vert_state[off_self_k + v3]);
                        let a2 = alpha_s * alpha_s;
                        let fn_mag = k_s * d_pen;
                        f_acc[0usize] += fn_mag * alpha_s * nx;
                        f_acc[1usize] += fn_mag * alpha_s * ny;
                        f_acc[2usize] += fn_mag * alpha_s * nz;
                        let kh = h_scale * k_s * a2;
                        h_acc[0usize] += kh * nx * nx;
                        h_acc[1usize] += kh * ny * ny;
                        h_acc[2usize] += kh * nz * nz;
                        h_acc[3usize] += kh * nx * ny;
                        h_acc[4usize] += kh * nx * nz;
                        h_acc[5usize] += kh * ny * nz;

                        if friction > 0.0_f32 {
                            let sdux = om_s * du[v0 * 3usize] + s_p * du[v1 * 3usize]
                                - om_t * du[v2 * 3usize]
                                - t_p * du[v3 * 3usize];
                            let sduy = om_s * du[v0 * 3usize + 1usize] + s_p * du[v1 * 3usize + 1usize]
                                - om_t * du[v2 * 3usize + 1usize]
                                - t_p * du[v3 * 3usize + 1usize];
                            let sduz = om_s * du[v0 * 3usize + 2usize] + s_p * du[v1 * 3usize + 2usize]
                                - om_t * du[v2 * 3usize + 2usize]
                                - t_p * du[v3 * 3usize + 2usize];
                            let du_n = sdux * nx + sduy * ny + sduz * nz;
                            let utx = sdux - du_n * nx;
                            let uty = sduy - du_n * ny;
                            let utz = sduz - du_n * nz;
                            let ut_norm = (utx * utx + uty * uty + utz * utz).sqrt();
                            let mut f1_eff = 2.0_f32 / eps_u;
                            if ut_norm < eps_u {
                                f1_eff = 2.0_f32 / eps_u - ut_norm / (eps_u * eps_u);
                            } else {
                                f1_eff = 1.0_f32 / ut_norm;
                            }
                            let w_f = friction * fn_mag * f1_eff;
                            f_acc[0usize] -= w_f * alpha_s * utx;
                            f_acc[1usize] -= w_f * alpha_s * uty;
                            f_acc[2usize] -= w_f * alpha_s * utz;
                            let wh = h_scale * w_f * a2;
                            h_acc[0usize] += wh * (1.0_f32 - nx * nx);
                            h_acc[1usize] += wh * (1.0_f32 - ny * ny);
                            h_acc[2usize] += wh * (1.0_f32 - nz * nz);
                            h_acc[3usize] += wh * (-nx * ny);
                            h_acc[4usize] += wh * (-nx * nz);
                            h_acc[5usize] += wh * (-ny * nz);
                        }
                    }
                }
            }
            sc_idx += 1usize;
        }
    }

    let (dx, dy, dz) = solve_3x3_ldlt_cube(&h_acc, &f_acc);
    let mut alpha = 1.0_f32;

    // Inversion-safe affine barrier across incident tets
    if comptime!(has_tets) {
        if tet_count <= 24usize {
            let mut k = 0usize;
            while k < tet_count {
                let cb = k * 4usize;
                alpha = tet_barrier_step_cube(
                    tet_cache[cb],
                    tet_cache[cb + 1usize],
                    tet_cache[cb + 2usize],
                    tet_cache[cb + 3usize],
                    dx,
                    dy,
                    dz,
                    alpha,
                );
                k += 1usize;
            }
        } else {
            let t_beg = topo_u32[(off_v_tet_off as usize) + i] as usize;
            let t_end = topo_u32[(off_v_tet_off as usize) + i + 1usize] as usize;
            let mut idx = t_beg;
            while idx < t_end {
                let packed = topo_u32[(off_v_tet_list as usize) + idx];
                let tid_e = (packed >> 2u32) as usize;
                let slot = packed & 3u32;
                let tv_base = (off_t_verts as usize) + tid_e * 4usize;
                let v0 = topo_u32[tv_base] as usize;
                let v1 = topo_u32[tv_base + 1usize] as usize;
                let v2 = topo_u32[tv_base + 2usize] as usize;
                let v3 = topo_u32[tv_base + 3usize] as usize;
                let tr_base = (off_t_rest as usize) + tid_e * 10usize;
                let g1x = elem_f32[tr_base + 1usize];
                let g1y = elem_f32[tr_base + 2usize];
                let g1z = elem_f32[tr_base + 3usize];
                let g2x = elem_f32[tr_base + 4usize];
                let g2y = elem_f32[tr_base + 5usize];
                let g2z = elem_f32[tr_base + 6usize];
                let g3x = elem_f32[tr_base + 7usize];
                let g3y = elem_f32[tr_base + 8usize];
                let g3z = elem_f32[tr_base + 9usize];
                let g0x = -(g1x + g2x + g3x);
                let g0y = -(g1y + g2y + g3y);
                let g0z = -(g1z + g2z + g3z);

                let (dx10x, dx10y, dx10z) = diff_pos_cube(pos, du_ro, v1, v0, nv_u);
                let (dx20x, dx20y, dx20z) = diff_pos_cube(pos, du_ro, v2, v0, nv_u);
                let (dx30x, dx30y, dx30z) = diff_pos_cube(pos, du_ro, v3, v0, nv_u);

                let f00 = dx10x * g1x + dx20x * g2x + dx30x * g3x;
                let f01 = dx10x * g1y + dx20x * g2y + dx30x * g3y;
                let f02 = dx10x * g1z + dx20x * g2z + dx30x * g3z;
                let f10 = dx10y * g1x + dx20y * g2x + dx30y * g3x;
                let f11 = dx10y * g1y + dx20y * g2y + dx30y * g3y;
                let f12 = dx10y * g1z + dx20y * g2z + dx30y * g3z;
                let f20 = dx10z * g1x + dx20z * g2x + dx30z * g3x;
                let f21 = dx10z * g1y + dx20z * g2y + dx30z * g3y;
                let f22 = dx10z * g1z + dx20z * g2z + dx30z * g3z;

                let c00 = f11 * f22 - f21 * f12;
                let c10 = f21 * f02 - f01 * f22;
                let c20 = f01 * f12 - f11 * f02;
                let c01 = f12 * f20 - f22 * f10;
                let c11 = f22 * f00 - f02 * f20;
                let c21 = f02 * f10 - f12 * f00;
                let c02 = f10 * f21 - f20 * f11;
                let c12 = f20 * f01 - f00 * f21;
                let c22 = f00 * f11 - f10 * f01;
                let j_cur = f00 * c00 + f10 * c10 + f20 * c20;

                let mut gsx = g3x;
                let mut gsy = g3y;
                let mut gsz = g3z;
                if slot == 0u32 {
                    gsx = g0x;
                    gsy = g0y;
                    gsz = g0z;
                } else if slot == 1u32 {
                    gsx = g1x;
                    gsy = g1y;
                    gsz = g1z;
                } else if slot == 2u32 {
                    gsx = g2x;
                    gsy = g2y;
                    gsz = g2z;
                }
                let wx = c00 * gsx + c01 * gsy + c02 * gsz;
                let wy = c10 * gsx + c11 * gsy + c12 * gsz;
                let wz = c20 * gsx + c21 * gsy + c22 * gsz;
                alpha = tet_barrier_step_cube(j_cur, wx, wy, wz, dx, dy, dz, alpha);
                idx += 1usize;
            }
        }
    }

    let a_clamped = alpha.clamp(0.0_f32, 1.0_f32);
    du[i3] = dux + a_clamped * dx;
    du[i3 + 1usize] = duy + a_clamped * dy;
    du[i3 + 2usize] = duz + a_clamped * dz;
}

#[cube(launch_unchecked)]
pub fn vbd_post_substep_kernel(
    pos_in: &[f32],
    pos_out: &mut [f32],
    du: &[f32],
    vert_state: &mut [f32],
    vert_static: &[f32],
    colliders: &[f32],
    sc_u32: &[u32],
    readback_u32: &[Atomic<u32>],
    nv: u32,
    nc: u32,
    off_sc_list: u32,
    off_sc_pairs: u32,
    h: f32,
    friction: f32,
    fz_hi: f32,
    fz_lo: f32,
    margin: f32,
    d_hat: f32,
    k_pen_base: f32,
    k_pen_max: f32,
    #[comptime] has_floor: bool,
    #[comptime] has_self_collision: bool,
    #[comptime] compute_metrics: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(VBD_WORKGROUP) + UNIT_POS;
    let valid = i_u32 < nv;
    let nv_u = nv as usize;
    let mut ke_v = 0.0_f32;
    let mut mx_v = 0.0_f32;
    let mut my_v = 0.0_f32;
    let mut mz_v = 0.0_f32;
    let mut m_v = 0.0_f32;
    let mut disp_v = 0.0_f32;

    if valid {
        let i = i_u32 as usize;
        let i3 = i * 3usize;
        let lo_off = 3usize * nv_u;
        let off_vel = 0usize;
        let off_accel = 3usize * nv_u;
        let off_floor_k = 9usize * nv_u;
        let off_floor_lam = 10usize * nv_u;
        let off_self_k = 11usize * nv_u;
        let off_col_dual = 12usize * nv_u;

        let dux = du[i3];
        let duy = du[i3 + 1usize];
        let duz = du[i3 + 2usize];
        let phix = pos_in[i3];
        let phiy = pos_in[i3 + 1usize];
        let phiz = pos_in[i3 + 2usize];
        let plox = pos_in[lo_off + i3];
        let ploy = pos_in[lo_off + i3 + 1usize];
        let ploz = pos_in[lo_off + i3 + 2usize];

        let (nhx, nlx) = accum_hi_lo(phix, plox, dux);
        let (nhy, nly) = accum_hi_lo(phiy, ploy, duy);
        let (nhz, nlz) = accum_hi_lo(phiz, ploz, duz);
        pos_out[i3] = nhx;
        pos_out[i3 + 1usize] = nhy;
        pos_out[i3 + 2usize] = nhz;
        pos_out[lo_off + i3] = nlx;
        pos_out[lo_off + i3 + 1usize] = nly;
        pos_out[lo_off + i3 + 2usize] = nlz;

        let inv_h = 1.0_f32 / h;
        let pinned = vert_static[nv_u + i];
        let mut vnx = 0.0_f32;
        let mut vny = 0.0_f32;
        let mut vnz = 0.0_f32;
        if pinned < 0.5_f32 {
            vnx = dux * inv_h;
            vny = duy * inv_h;
            vnz = duz * inv_h;
            let vox = vert_state[off_vel + i3];
            let voy = vert_state[off_vel + i3 + 1usize];
            let voz = vert_state[off_vel + i3 + 2usize];
            vert_state[off_accel + i3] = (vnx - vox) * inv_h;
            vert_state[off_accel + i3 + 1usize] = (vny - voy) * inv_h;
            vert_state[off_accel + i3 + 2usize] = (vnz - voz) * inv_h;
        } else {
            vert_state[off_accel + i3] = 0.0_f32;
            vert_state[off_accel + i3 + 1usize] = 0.0_f32;
            vert_state[off_accel + i3 + 2usize] = 0.0_f32;
        }
        vert_state[off_vel + i3] = vnx;
        vert_state[off_vel + i3 + 1usize] = vny;
        vert_state[off_vel + i3 + 2usize] = vnz;

        let nc_u = nc as usize;
        if pinned < 0.5_f32 {
            let m_i = vert_static[i];
            let h2 = h * h;
            let k_base = (10.0_f32 * m_i / h2).max(k_pen_base);
            let k_max = (1.0e3_f32 * m_i / h2).max(k_pen_max);
            let lam_max = k_max * margin.max(0.01_f32);
            let pen_thresh = 0.25_f32 * margin.max(1.0e-3_f32);
            let beta_al = 0.5_f32;

            if comptime!(has_floor) {
                let fk = vert_state[off_floor_k + i];
                let flam = vert_state[off_floor_lam + i];
                let phi_floor = ((phiz - fz_hi) + (ploz - fz_lo)) + duz;
                let dp_f = margin - phi_floor;
                if flam + fk * dp_f > 0.0_f32 {
                    vert_state[off_floor_lam + i] = (flam + beta_al * fk * dp_f).clamp(0.0_f32, lam_max);
                    if dp_f > pen_thresh {
                        vert_state[off_floor_k + i] = (1.5_f32 * fk).min(k_max);
                    }
                } else {
                    vert_state[off_floor_lam + i] = 0.0_f32;
                    vert_state[off_floor_k + i] = (0.8_f32 * fk).max(k_base);
                }
            }

            if nc_u > 0usize {
                let mut f_dummy = Array::<f32>::new(3usize);
                let mut h_dummy = Array::<f32>::new(6usize);
                let mut cid = 0usize;
                while cid < nc_u {
                    let ck_idx = off_col_dual + (2usize * cid) * nv_u + i;
                    let kc = vert_state[ck_idx];
                    let lam = vert_state[ck_idx + nv_u];
                    let cb = cid * 24usize;
                    let rx = ((phix - colliders[cb]) + (plox - colliders[cb + 18usize])) + dux;
                    let ry = ((phiy - colliders[cb + 1usize]) + (ploy - colliders[cb + 19usize])) + duy;
                    let rz = ((phiz - colliders[cb + 2usize]) + (ploz - colliders[cb + 20usize])) + duz;
                    let (phi, cnx, cny, cnz) = collider_sdf_rel_cube(colliders, cid, rx, ry, rz);
                    let vx = colliders[cb + 7usize];
                    let vy = colliders[cb + 8usize];
                    let vz = colliders[cb + 9usize];
                    let wx = colliders[cb + 10usize];
                    let wy = colliders[cb + 11usize];
                    let wz = colliders[cb + 12usize];
                    let mu_c = colliders[cb + 17usize];
                    let vsx = vx + (wy * rz - wz * ry);
                    let vsy = vy + (wz * rx - wx * rz);
                    let vsz = vz + (wx * ry - wy * rx);
                    let mu_eff = 0.5_f32 * (friction + mu_c.max(0.0_f32));
                    let (fn_mag, dp, fcx, fcy, fcz) = eval_contact_cube(
                        dux,
                        duy,
                        duz,
                        phi,
                        cnx,
                        cny,
                        cnz,
                        vsx,
                        vsy,
                        vsz,
                        margin,
                        kc,
                        lam,
                        mu_eff,
                        h,
                        &mut f_dummy,
                        &mut h_dummy,
                    );
                    if fn_mag > 0.0_f32 {
                        let fbx = -fcx;
                        let fby = -fcy;
                        let fbz = -fcz;
                        let tbx = ry * fbz - rz * fby;
                        let tby = rz * fbx - rx * fbz;
                        let tbz = rx * fby - ry * fbx;
                        let wb = 8usize + cid * 6usize;
                        atomic_add_f32_cas(readback_u32, wb, fbx);
                        atomic_add_f32_cas(readback_u32, wb + 1usize, fby);
                        atomic_add_f32_cas(readback_u32, wb + 2usize, fbz);
                        atomic_add_f32_cas(readback_u32, wb + 3usize, tbx);
                        atomic_add_f32_cas(readback_u32, wb + 4usize, tby);
                        atomic_add_f32_cas(readback_u32, wb + 5usize, tbz);

                        vert_state[ck_idx + nv_u] = (lam + beta_al * kc * dp).clamp(0.0_f32, lam_max);
                        if dp > pen_thresh {
                            vert_state[ck_idx] = (1.5_f32 * kc).min(k_max);
                        }
                    } else {
                        vert_state[ck_idx + nv_u] = 0.0_f32;
                        vert_state[ck_idx] = (0.8_f32 * kc).max(k_base);
                    }
                    cid += 1usize;
                }
            }

            if comptime!(has_self_collision) {
                let sc_beg = sc_u32[i] as usize;
                let sc_end = sc_u32[i + 1usize] as usize;
                let mut max_sp = 0.0_f32;
                let mut sc_idx = sc_beg;
                while sc_idx < sc_end {
                    let packed = sc_u32[(off_sc_list as usize) + sc_idx];
                    let pid = (packed >> 3u32) as usize;
                    let kind_bit = (packed >> 2u32) & 1u32;
                    let slot = packed & 3u32;
                    let pb = (off_sc_pairs as usize) + pid * 5usize;
                    let v0 = sc_u32[pb] as usize;
                    let v1 = sc_u32[pb + 1usize] as usize;
                    let v2 = sc_u32[pb + 2usize] as usize;
                    let v3 = sc_u32[pb + 3usize] as usize;
                    if kind_bit == 0u32 {
                        let mut other = v0;
                        if slot == 0u32 {
                            other = v1;
                        }
                        let (dx, dy, dz) = diff_pos_cube(pos_in, du, i, other, nv_u);
                        let dp = d_hat - (dx * dx + dy * dy + dz * dz).sqrt();
                        max_sp = max_sp.max(dp);
                    } else {
                        let (e1x, e1y, e1z) = diff_pos_cube(pos_in, du, v1, v0, nv_u);
                        let (e20x, e20y, e20z) = diff_pos_cube(pos_in, du, v2, v0, nv_u);
                        let (e30x, e30y, e30z) = diff_pos_cube(pos_in, du, v3, v0, nv_u);
                        let (s_p, t_p) = closest_seg_seg_cube(
                            0.0_f32, 0.0_f32, 0.0_f32, e1x, e1y, e1z, e20x, e20y, e20z, e30x, e30y, e30z,
                        );
                        let om_t = 1.0_f32 - t_p;
                        let dx = s_p * e1x - (om_t * e20x + t_p * e30x);
                        let dy = s_p * e1y - (om_t * e20y + t_p * e30y);
                        let dz = s_p * e1z - (om_t * e20z + t_p * e30z);
                        let dp = d_hat - (dx * dx + dy * dy + dz * dz).sqrt();
                        max_sp = max_sp.max(dp);
                    }
                    sc_idx += 1usize;
                }
                let k_self_base = (25.0_f32 * m_i / h2).max(k_pen_base);
                let ks = vert_state[off_self_k + i];
                if max_sp > 0.1_f32 * d_hat {
                    vert_state[off_self_k + i] = (1.5_f32 * ks).min(k_max);
                } else if max_sp <= 0.0_f32 {
                    vert_state[off_self_k + i] = (0.85_f32 * ks).max(k_self_base);
                }
            }
        }

        if comptime!(compute_metrics) {
            let m = vert_static[i];
            m_v = m;
            ke_v = 0.5_f32 * m * (vnx * vnx + vny * vny + vnz * vnz);
            mx_v = m * (nhx + nlx);
            my_v = m * (nhy + nly);
            mz_v = m * (nhz + nlz);
            let off_r_hi = 2usize * nv_u;
            let off_r_lo = 5usize * nv_u;
            let dxr = (nhx - vert_static[off_r_hi + i3]) + (nlx - vert_static[off_r_lo + i3]);
            let dyr = (nhy - vert_static[off_r_hi + i3 + 1usize]) + (nly - vert_static[off_r_lo + i3 + 1usize]);
            let dzr = (nhz - vert_static[off_r_hi + i3 + 2usize]) + (nlz - vert_static[off_r_lo + i3 + 2usize]);
            disp_v = (dxr * dxr + dyr * dyr + dzr * dzr).sqrt();
        }
    }

    if comptime!(compute_metrics) {
        let mut s_ke = Shared::<[f32]>::new_slice(64usize);
        let mut s_mx = Shared::<[f32]>::new_slice(64usize);
        let mut s_my = Shared::<[f32]>::new_slice(64usize);
        let mut s_mz = Shared::<[f32]>::new_slice(64usize);
        let mut s_m = Shared::<[f32]>::new_slice(64usize);
        let mut s_d = Shared::<[f32]>::new_slice(64usize);

        let u = UNIT_POS as usize;
        s_ke[u] = ke_v;
        s_mx[u] = mx_v;
        s_my[u] = my_v;
        s_mz[u] = mz_v;
        s_m[u] = m_v;
        s_d[u] = disp_v;
        sync_cube();

        let mut stride = 32usize;
        while stride > 0usize {
            if u < stride {
                s_ke[u] += s_ke[u + stride];
                s_mx[u] += s_mx[u + stride];
                s_my[u] += s_my[u + stride];
                s_mz[u] += s_mz[u + stride];
                s_m[u] += s_m[u + stride];
                s_d[u] = s_d[u].max(s_d[u + stride]);
            }
            sync_cube();
            stride /= 2usize;
        }
        if UNIT_POS == 0u32 {
            atomic_add_f32_cas(readback_u32, 0usize, s_ke[0usize]);
            atomic_add_f32_cas(readback_u32, 1usize, s_mx[0usize]);
            atomic_add_f32_cas(readback_u32, 2usize, s_my[0usize]);
            atomic_add_f32_cas(readback_u32, 3usize, s_mz[0usize]);
            atomic_add_f32_cas(readback_u32, 4usize, s_m[0usize]);
            atomic_max_f32_cas(readback_u32, 5usize, s_d[0usize]);
        }
    }
}

#[cube(launch_unchecked)]
pub fn vbd_elem_metrics_kernel(
    pos: &[f32],
    topo_u32: &[u32],
    elem_f32: &[f32],
    readback_u32: &[Atomic<u32>],
    nv: u32,
    ne: u32,
    nb: u32,
    nt: u32,
    nr: u32,
    off_e_verts: u32,
    off_b_verts: u32,
    off_t_verts: u32,
    off_r_verts: u32,
    off_b_props: u32,
    off_t_rest: u32,
    off_r_props: u32,
    mu: f32,
    lam_nh: f32,
) {
    let tid = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(VBD_WORKGROUP) + UNIT_POS;
    let tid_u = tid as usize;
    let nv_u = nv as usize;
    let ne_u = ne as usize;
    let nb_u = nb as usize;
    let nt_u = nt as usize;
    let nr_u = nr as usize;

    let mut pe_v = 0.0_f32;
    let mut min_j_v = 1.0e30_f32;

    if tid_u < ne_u {
        let ev_base = (off_e_verts as usize) + tid_u * 2usize;
        let a = topo_u32[ev_base] as usize;
        let b = topo_u32[ev_base + 1usize] as usize;
        let l0 = elem_f32[tid_u * 2usize];
        let ks = elem_f32[tid_u * 2usize + 1usize];
        let (dx, dy, dz) = diff_pos_base_cube(pos, a, b, nv_u);
        let l = (dx * dx + dy * dy + dz * dz).sqrt();
        let dl = l - l0;
        pe_v += 0.5_f32 * ks * dl * dl;
    }

    if tid_u < nb_u {
        let bp_base = (off_b_props as usize) + tid_u * 2usize;
        let theta0 = elem_f32[bp_base];
        let kb = elem_f32[bp_base + 1usize];
        if kb > 0.0_f32 {
            let bv_base = (off_b_verts as usize) + tid_u * 4usize;
            let v0 = topo_u32[bv_base] as usize;
            let v1 = topo_u32[bv_base + 1usize] as usize;
            let v2 = topo_u32[bv_base + 2usize] as usize;
            let v3 = topo_u32[bv_base + 3usize] as usize;
            let (ex, ey, ez) = diff_pos_base_cube(pos, v1, v0, nv_u);
            let e_len = (ex * ex + ey * ey + ez * ez).sqrt();
            if e_len > 1.0e-9_f32 {
                let ehx = ex / e_len;
                let ehy = ey / e_len;
                let ehz = ez / e_len;
                let (e02x, e02y, e02z) = diff_pos_base_cube(pos, v2, v0, nv_u);
                let (e03x, e03y, e03z) = diff_pos_base_cube(pos, v3, v0, nv_u);
                let n1x = ey * e02z - ez * e02y;
                let n1y = ez * e02x - ex * e02z;
                let n1z = ex * e02y - ey * e02x;
                let n2x = e03y * ez - e03z * ey;
                let n2y = e03z * ex - e03x * ez;
                let n2z = e03x * ey - e03y * ex;
                let n1_l2 = n1x * n1x + n1y * n1y + n1z * n1z;
                let n2_l2 = n2x * n2x + n2y * n2y + n2z * n2z;
                if n1_l2 > 1.0e-18_f32 && n2_l2 > 1.0e-18_f32 {
                    let inv1 = 1.0_f32 / n1_l2.sqrt();
                    let inv2 = 1.0_f32 / n2_l2.sqrt();
                    let n1hx = n1x * inv1;
                    let n1hy = n1y * inv1;
                    let n1hz = n1z * inv1;
                    let n2hx = n2x * inv2;
                    let n2hy = n2y * inv2;
                    let n2hz = n2z * inv2;
                    let cos_t = (n1hx * n2hx + n1hy * n2hy + n1hz * n2hz).clamp(-1.0_f32, 1.0_f32);
                    let cx = n2hy * n1hz - n2hz * n1hy;
                    let cy = n2hz * n1hx - n2hx * n1hz;
                    let cz = n2hx * n1hy - n2hy * n1hx;
                    let sin_t = cx * ehx + cy * ehy + cz * ehz;
                    let mut theta = 0.0_f32;
                    if sin_t.abs() + cos_t.abs() > 1.0e-12_f32 {
                        theta = sin_t.atan2(cos_t);
                    }
                    let dtheta = theta - theta0;
                    pe_v += 0.5_f32 * kb * dtheta * dtheta;
                }
            }
        }
    }

    if tid_u < nt_u {
        let tv_base = (off_t_verts as usize) + tid_u * 4usize;
        let v0 = topo_u32[tv_base] as usize;
        let v1 = topo_u32[tv_base + 1usize] as usize;
        let v2 = topo_u32[tv_base + 2usize] as usize;
        let v3 = topo_u32[tv_base + 3usize] as usize;
        let tr_base = (off_t_rest as usize) + tid_u * 10usize;
        let v_rest = elem_f32[tr_base];
        let g1x = elem_f32[tr_base + 1usize];
        let g1y = elem_f32[tr_base + 2usize];
        let g1z = elem_f32[tr_base + 3usize];
        let g2x = elem_f32[tr_base + 4usize];
        let g2y = elem_f32[tr_base + 5usize];
        let g2z = elem_f32[tr_base + 6usize];
        let g3x = elem_f32[tr_base + 7usize];
        let g3y = elem_f32[tr_base + 8usize];
        let g3z = elem_f32[tr_base + 9usize];

        let (dx10x, dx10y, dx10z) = diff_pos_base_cube(pos, v1, v0, nv_u);
        let (dx20x, dx20y, dx20z) = diff_pos_base_cube(pos, v2, v0, nv_u);
        let (dx30x, dx30y, dx30z) = diff_pos_base_cube(pos, v3, v0, nv_u);

        let f00 = dx10x * g1x + dx20x * g2x + dx30x * g3x;
        let f01 = dx10x * g1y + dx20x * g2y + dx30x * g3y;
        let f02 = dx10x * g1z + dx20x * g2z + dx30x * g3z;
        let f10 = dx10y * g1x + dx20y * g2x + dx30y * g3x;
        let f11 = dx10y * g1y + dx20y * g2y + dx30y * g3y;
        let f12 = dx10y * g1z + dx20y * g2z + dx30y * g3z;
        let f20 = dx10z * g1x + dx20z * g2x + dx30z * g3x;
        let f21 = dx10z * g1y + dx20z * g2y + dx30z * g3y;
        let f22 = dx10z * g1z + dx20z * g2z + dx30z * g3z;
        let c00 = f11 * f22 - f21 * f12;
        let c10 = f21 * f02 - f01 * f22;
        let c20 = f01 * f12 - f11 * f02;
        let j_det = f00 * c00 + f10 * c10 + f20 * c20;
        let ic =
            f00 * f00 + f01 * f01 + f02 * f02 + f10 * f10 + f11 * f11 + f12 * f12 + f20 * f20 + f21 * f21 + f22 * f22;
        let psi = 0.5_f32 * mu * (ic - 3.0_f32) - mu * (j_det - 1.0_f32)
            + 0.5_f32 * lam_nh * (j_det - 1.0_f32) * (j_det - 1.0_f32);
        pe_v += v_rest * psi;
        min_j_v = j_det;
    }

    if tid_u < nr_u {
        let kb = elem_f32[(off_r_props as usize) + tid_u];
        if kb > 0.0_f32 {
            let rv_base = (off_r_verts as usize) + tid_u * 3usize;
            let vm = topo_u32[rv_base] as usize;
            let vi = topo_u32[rv_base + 1usize] as usize;
            let vp = topo_u32[rv_base + 2usize] as usize;
            let (e1x, e1y, e1z) = diff_pos_base_cube(pos, vi, vm, nv_u);
            let (e2x, e2y, e2z) = diff_pos_base_cube(pos, vp, vi, nv_u);
            let l1 = (e1x * e1x + e1y * e1y + e1z * e1z).sqrt();
            let l2 = (e2x * e2x + e2y * e2y + e2z * e2z).sqrt();
            if l1 > 1.0e-10_f32 && l2 > 1.0e-10_f32 {
                let rx = e2x / l2 - e1x / l1;
                let ry = e2y / l2 - e1y / l1;
                let rz = e2z / l2 - e1z / l1;
                pe_v += 0.5_f32 * kb * (rx * rx + ry * ry + rz * rz);
            }
        }
    }

    let mut s_pe = Shared::<[f32]>::new_slice(64usize);
    let mut s_mj = Shared::<[f32]>::new_slice(64usize);
    let u = UNIT_POS as usize;
    s_pe[u] = pe_v;
    s_mj[u] = min_j_v;
    sync_cube();

    let mut stride = 32usize;
    while stride > 0usize {
        if u < stride {
            s_pe[u] += s_pe[u + stride];
            s_mj[u] = s_mj[u].min(s_mj[u + stride]);
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        atomic_add_f32_cas(readback_u32, 6usize, s_pe[0usize]);
        atomic_min_f32_cas(readback_u32, 7usize, s_mj[0usize]);
    }
}

// ------------------------------------------------------------------ GPU solver host wrapper

/// Advances kinematic rigid-body collider poses from start-of-macro-step `base` to `t_sub` into
/// `out` (24 floats/collider) on GPU so all VBD substeps execute in one uninterrupted command
/// buffer without per-substep host uploads.
#[cube(launch_unchecked)]
pub fn vbd_advance_colliders_kernel(base: &[f32], out: &mut [f32], nc: u32, t_sub: f32) {
    let cid_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(VBD_WORKGROUP) + UNIT_POS;
    if cid_u32 >= nc {
        terminate!();
    }
    let b = (cid_u32 as usize) * 24usize;
    let cx0_hi = base[b];
    let cy0_hi = base[b + 1usize];
    let cz0_hi = base[b + 2usize];
    let qw0 = base[b + 3usize];
    let qx0 = base[b + 4usize];
    let qy0 = base[b + 5usize];
    let qz0 = base[b + 6usize];
    let vx = base[b + 7usize];
    let vy = base[b + 8usize];
    let vz = base[b + 9usize];
    let wx = base[b + 10usize];
    let wy = base[b + 11usize];
    let wz = base[b + 12usize];
    let cx0_lo = base[b + 18usize];
    let cy0_lo = base[b + 19usize];
    let cz0_lo = base[b + 20usize];

    let (cx_hi, cx_lo) = accum_hi_lo(cx0_hi, cx0_lo, vx * t_sub);
    let (cy_hi, cy_lo) = accum_hi_lo(cy0_hi, cy0_lo, vy * t_sub);
    let (cz_hi, cz_lo) = accum_hi_lo(cz0_hi, cz0_lo, vz * t_sub);

    let mut qw = qw0;
    let mut qx = qx0;
    let mut qy = qy0;
    let mut qz = qz0;
    if t_sub != 0.0_f32 {
        let w2 = wx * wx + wy * wy + wz * wz;
        if w2 > 1.0e-20_f32 {
            let wn = w2.sqrt();
            let half_th = 0.5_f32 * wn * t_sub;
            let c = if half_th.abs() < 1.0e-3_f32 {
                let h2 = half_th * half_th;
                1.0_f32 - 0.5_f32 * h2
            } else {
                half_th.cos()
            };
            let s_over_w = if half_th.abs() < 1.0e-3_f32 {
                let h2 = half_th * half_th;
                0.5_f32 * t_sub * (1.0_f32 - h2 / 6.0_f32)
            } else {
                half_th.sin() / wn
            };
            let dqw = c;
            let dqx = s_over_w * wx;
            let dqy = s_over_w * wy;
            let dqz = s_over_w * wz;
            let nqw = dqw * qw0 - dqx * qx0 - dqy * qy0 - dqz * qz0;
            let nqx = dqw * qx0 + dqx * qw0 + dqy * qz0 - dqz * qy0;
            let nqy = dqw * qy0 - dqx * qz0 + dqy * qw0 + dqz * qx0;
            let nqz = dqw * qz0 + dqx * qy0 - dqy * qx0 + dqz * qw0;
            let qn = (nqw * nqw + nqx * nqx + nqy * nqy + nqz * nqz).sqrt().max(1.0e-12_f32);
            let inv_q = 1.0_f32 / qn;
            qw = nqw * inv_q;
            qx = nqx * inv_q;
            qy = nqy * inv_q;
            qz = nqz * inv_q;
        }
    }

    out[b] = cx_hi;
    out[b + 1usize] = cy_hi;
    out[b + 2usize] = cz_hi;
    out[b + 3usize] = qw;
    out[b + 4usize] = qx;
    out[b + 5usize] = qy;
    out[b + 6usize] = qz;
    out[b + 7usize] = vx;
    out[b + 8usize] = vy;
    out[b + 9usize] = vz;
    out[b + 10usize] = wx;
    out[b + 11usize] = wy;
    out[b + 12usize] = wz;
    out[b + 13usize] = base[b + 13usize];
    out[b + 14usize] = base[b + 14usize];
    out[b + 15usize] = base[b + 15usize];
    out[b + 16usize] = base[b + 16usize];
    out[b + 17usize] = base[b + 17usize];
    out[b + 18usize] = cx_lo;
    out[b + 19usize] = cy_lo;
    out[b + 20usize] = cz_lo;
    out[b + 21usize] = 0.0_f32;
    out[b + 22usize] = 0.0_f32;
    out[b + 23usize] = 0.0_f32;
}

fn pack_colliders_base(colliders: &[Collider], origin: [f64; 3], out: &mut [f32]) {
    for (cid, col) in colliders.iter().enumerate() {
        let b = cid * 24;
        let rx = col.pos[0] - origin[0];
        let ry = col.pos[1] - origin[1];
        let rz = col.pos[2] - origin[2];
        let cx_hi = rx as f32;
        let cy_hi = ry as f32;
        let cz_hi = rz as f32;
        let cx_lo = (rx - cx_hi as f64) as f32;
        let cy_lo = (ry - cy_hi as f64) as f32;
        let cz_lo = (rz - cz_hi as f64) as f32;
        out[b] = cx_hi;
        out[b + 1] = cy_hi;
        out[b + 2] = cz_hi;
        out[b + 3] = col.quat[0] as f32;
        out[b + 4] = col.quat[1] as f32;
        out[b + 5] = col.quat[2] as f32;
        out[b + 6] = col.quat[3] as f32;
        out[b + 7] = col.vel[0] as f32;
        out[b + 8] = col.vel[1] as f32;
        out[b + 9] = col.vel[2] as f32;
        out[b + 10] = col.angvel[0] as f32;
        out[b + 11] = col.angvel[1] as f32;
        out[b + 12] = col.angvel[2] as f32;
        out[b + 13] = (col.kind as u32) as f32;
        out[b + 14] = col.dims[0] as f32;
        out[b + 15] = col.dims[1] as f32;
        out[b + 16] = col.dims[2] as f32;
        out[b + 17] = col.friction as f32;
        out[b + 18] = cx_lo;
        out[b + 19] = cy_lo;
        out[b + 20] = cz_lo;
        out[b + 21] = 0.0;
        out[b + 22] = 0.0;
        out[b + 23] = 0.0;
    }
}

#[cfg(test)]
fn quat_advance_f64(q: [f64; 4], w: [f64; 3], dt: f64) -> [f64; 4] {
    let wn = vnorm(w);
    let th = wn * dt;
    let dq = if th < 1e-12 {
        [1.0, 0.5 * w[0] * dt, 0.5 * w[1] * dt, 0.5 * w[2] * dt]
    } else {
        let half = 0.5 * th;
        let s = half.sin() / wn;
        [half.cos(), w[0] * s, w[1] * s, w[2] * s]
    };
    let r = [
        dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3],
        dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2],
        dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1],
        dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0],
    ];
    let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
    if n > 0.0 { [r[0] / n, r[1] / n, r[2] / n, r[3] / n] } else { r }
}

pub struct GpuVbdSolver {
    pub problem: VbdProblem,
    pub device: DeviceInfo,
    client: Client,
    origin: [f64; 3],
    pos_h: Handle,
    pos_next_h: Handle,
    du_h: Handle,
    vert_state_h: Handle,
    vert_static_h: Handle,
    topo_u32_h: Handle,
    elem_f32_h: Handle,
    colliders_base_h: Handle,
    colliders_h: Handle,
    sc_u32_h: Handle,
    readback_h: Handle,
    topo_len: usize,
    elem_len: usize,
    colliders_cap: usize,
    col_state_cap: usize,
    sc_u32_cap: usize,
    wrench_cap: usize,
    col_ids: Vec<i32>,
    col_buf: Vec<f32>,
    readback_init_buf: Vec<u32>,
    sc_scratch: SelfContactScratch,
    sc_list: SelfContactList,
    sc_pack_buf: Vec<u32>,
    pos_read_buf: Vec<[f64; 3]>,
    off_color_verts: u32,
    off_v_edge_list: u32,
    off_e_verts: u32,
    off_v_bend_off: u32,
    off_v_bend_list: u32,
    off_b_verts: u32,
    off_v_tet_off: u32,
    off_v_tet_list: u32,
    off_t_verts: u32,
    off_v_rod_off: u32,
    off_v_rod_list: u32,
    off_r_verts: u32,
    off_b_props: u32,
    off_t_rest: u32,
    off_t_cprev: u32,
    off_r_props: u32,
    last_stats: VbdStepStats,
}

impl GpuVbdSolver {
    pub fn new(problem: VbdProblem, dev: DeviceInfo) -> Result<Self, String> {
        let client = init_client(&dev)?;
        let nv = problem.num_verts();
        let ne = problem.edges.len();
        let nb = problem.bends.len();
        let nt = problem.tets.len();
        let nr = problem.rods.len();

        let mut total_m = 0.0;
        let mut com = [0.0; 3];
        let mut centroid = [0.0; 3];
        for i in 0..nv {
            let m = problem.masses[i];
            total_m += m;
            com = vadd(com, vscale(problem.rest_pos[i], m));
            centroid = vadd(centroid, problem.rest_pos[i]);
        }
        if total_m > 0.0 {
            com = vscale(com, 1.0 / total_m);
        }
        if nv > 0 {
            centroid = vscale(centroid, 1.0 / (nv as f64));
        }
        let origin = if total_m > 0.0 { com } else { centroid };

        let mut pos_host = vec![0.0_f32; 6 * nv];
        for (i, p) in problem.rest_pos.iter().enumerate() {
            for a in 0..3 {
                let rel = p[a] - origin[a];
                let hi = rel as f32;
                let lo = (rel - hi as f64) as f32;
                pos_host[3 * i + a] = hi;
                pos_host[3 * nv + 3 * i + a] = lo;
            }
        }

        let col_state_cap = 4usize;
        let vert_state_host = vec![0.0_f32; (12 + 2 * col_state_cap) * nv];

        let mut vert_static_host = Vec::with_capacity(8 * nv);
        for &m in &problem.masses {
            vert_static_host.push(m as f32);
        }
        for &pin in &problem.pinned {
            vert_static_host.push(if pin { 1.0_f32 } else { 0.0_f32 });
        }
        vert_static_host.extend_from_slice(&pos_host);

        let mut topo: Vec<u32> = Vec::new();
        topo.extend_from_slice(&problem.v_edge_off);
        let off_v_edge_list = topo.len() as u32;
        if problem.v_edge_list.is_empty() {
            topo.push(0);
        } else {
            topo.extend_from_slice(&problem.v_edge_list);
        }
        let off_e_verts = topo.len() as u32;
        if problem.edges.is_empty() {
            topo.extend_from_slice(&[0, 0]);
        } else {
            for e in &problem.edges {
                topo.push(e.a);
                topo.push(e.b);
            }
        }
        let off_v_bend_off = topo.len() as u32;
        topo.extend_from_slice(&problem.v_bend_off);
        let off_v_bend_list = topo.len() as u32;
        if problem.v_bend_list.is_empty() {
            topo.push(0);
        } else {
            topo.extend_from_slice(&problem.v_bend_list);
        }
        let off_b_verts = topo.len() as u32;
        if problem.bends.is_empty() {
            topo.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            for b in &problem.bends {
                topo.push(b.v0);
                topo.push(b.v1);
                topo.push(b.v2);
                topo.push(b.v3);
            }
        }
        let off_v_tet_off = topo.len() as u32;
        topo.extend_from_slice(&problem.v_tet_off);
        let off_v_tet_list = topo.len() as u32;
        if problem.v_tet_list.is_empty() {
            topo.push(0);
        } else {
            topo.extend_from_slice(&problem.v_tet_list);
        }
        let off_t_verts = topo.len() as u32;
        if problem.tets.is_empty() {
            topo.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            for t in &problem.tets {
                topo.extend_from_slice(&t.v);
            }
        }
        let off_v_rod_off = topo.len() as u32;
        topo.extend_from_slice(&problem.v_rod_off);
        let off_v_rod_list = topo.len() as u32;
        if problem.v_rod_list.is_empty() {
            topo.push(0);
        } else {
            topo.extend_from_slice(&problem.v_rod_list);
        }
        let off_r_verts = topo.len() as u32;
        if problem.rods.is_empty() {
            topo.extend_from_slice(&[0, 0, 0]);
        } else {
            for r in &problem.rods {
                topo.extend_from_slice(&r.v);
            }
        }
        let off_color_verts = topo.len() as u32;
        if problem.coloring.color_verts.is_empty() {
            topo.push(0);
        } else {
            topo.extend_from_slice(&problem.coloring.color_verts);
        }

        let mut elem_f32: Vec<f32> = Vec::new();
        if ne == 0 {
            elem_f32.extend_from_slice(&[0.0, 0.0]);
        } else {
            for e in &problem.edges {
                elem_f32.push(e.rest_len as f32);
                elem_f32.push(e.stiffness as f32);
            }
        }
        let off_b_props = elem_f32.len() as u32;
        if nb == 0 {
            elem_f32.extend_from_slice(&[0.0, 0.0]);
        } else {
            for b in &problem.bends {
                elem_f32.push(b.rest_angle as f32);
                elem_f32.push(b.k_bend as f32);
            }
        }
        let off_t_rest = elem_f32.len() as u32;
        if nt == 0 {
            elem_f32.extend_from_slice(&[0.0; 10]);
        } else {
            for t in &problem.tets {
                elem_f32.push(t.rest_vol as f32);
                for k in 1..4 {
                    elem_f32.push(t.g[k][0] as f32);
                    elem_f32.push(t.g[k][1] as f32);
                    elem_f32.push(t.g[k][2] as f32);
                }
            }
        }
        let off_t_cprev = elem_f32.len() as u32;
        elem_f32.resize(elem_f32.len() + (6 * nt).max(6), 0.0_f32);
        let off_r_props = elem_f32.len() as u32;
        if nr == 0 {
            elem_f32.push(0.0);
        } else {
            for r in &problem.rods {
                elem_f32.push(r.k_bend as f32);
            }
        }

        let pos_h = HostStaging::upload_slice(&client, &pos_host);
        let pos_next_h = HostStaging::upload_slice(&client, &pos_host);
        let du_h = HostStaging::upload_slice(&client, &vec![0.0_f32; (3 * nv).max(3)]);
        let vert_state_h = HostStaging::upload_slice(&client, &vert_state_host);
        let vert_static_h = HostStaging::upload_slice(&client, &vert_static_host);
        let topo_u32_h = HostStaging::upload_slice(&client, &topo);
        let elem_f32_h = HostStaging::upload_slice(&client, &elem_f32);
        let colliders_cap = 4usize;
        let wrench_cap = 4usize;
        let sc_u32_cap = (nv + 1 + 16).max(32);
        let colliders_base_h = HostStaging::upload_slice(&client, &vec![0.0_f32; 24 * colliders_cap]);
        let colliders_h = HostStaging::upload_slice(&client, &vec![0.0_f32; 24 * colliders_cap]);
        let sc_u32_h = HostStaging::upload_slice(&client, &vec![0u32; sc_u32_cap]);
        let readback_h = HostStaging::upload_slice(&client, &vec![0u32; 8 + 6 * wrench_cap]);

        let last_stats = VbdStepStats {
            vertex_count: nv,
            kinetic_energy: 0.0,
            elastic_energy: 0.0,
            com,
            max_disp: 0.0,
            min_det_f: 1.0,
            dissipation_power: 0.0,
        };

        Ok(Self {
            problem,
            device: dev,
            client,
            origin,
            pos_h,
            pos_next_h,
            du_h,
            vert_state_h,
            vert_static_h,
            topo_u32_h,
            elem_f32_h,
            colliders_base_h,
            colliders_h,
            sc_u32_h,
            readback_h,
            topo_len: topo.len(),
            elem_len: elem_f32.len(),
            colliders_cap,
            col_state_cap,
            sc_u32_cap,
            wrench_cap,
            col_ids: Vec::new(),
            col_buf: vec![0.0_f32; 24 * colliders_cap],
            readback_init_buf: vec![0u32; 8 + 6 * wrench_cap],
            sc_scratch: SelfContactScratch::default(),
            sc_list: SelfContactList::empty(nv),
            sc_pack_buf: Vec::new(),
            pos_read_buf: vec![[0.0; 3]; nv],
            off_color_verts,
            off_v_edge_list,
            off_e_verts,
            off_v_bend_off,
            off_v_bend_list,
            off_b_verts,
            off_v_tet_off,
            off_v_tet_list,
            off_t_verts,
            off_v_rod_off,
            off_v_rod_list,
            off_r_verts,
            off_b_props,
            off_t_rest,
            off_t_cprev,
            off_r_props,
            last_stats,
        })
    }

    pub fn stats(&self) -> VbdStepStats {
        self.last_stats
    }

    fn read_positions_into(&self, out: &mut Vec<[f64; 3]>) -> Result<(), String> {
        let raw: Vec<f32> = HostStaging::read_typed(&self.client, self.pos_h.clone())?;
        let nv = self.problem.num_verts();
        let (hi, lo) = raw.split_at(3 * nv);
        out.resize(nv, [0.0; 3]);
        for i in 0..nv {
            let b = i * 3;
            out[i] = [
                self.origin[0] + hi[b] as f64 + lo[b] as f64,
                self.origin[1] + hi[b + 1] as f64 + lo[b + 1] as f64,
                self.origin[2] + hi[b + 2] as f64 + lo[b + 2] as f64,
            ];
        }
        Ok(())
    }

    fn refresh_pos_read_buf(&mut self) -> Result<(), String> {
        let raw: Vec<f32> = HostStaging::read_typed(&self.client, self.pos_h.clone())?;
        let nv = self.problem.num_verts();
        let (hi, lo) = raw.split_at(3 * nv);
        self.pos_read_buf.resize(nv, [0.0; 3]);
        for i in 0..nv {
            let b = i * 3;
            self.pos_read_buf[i] = [
                self.origin[0] + hi[b] as f64 + lo[b] as f64,
                self.origin[1] + hi[b + 1] as f64 + lo[b + 1] as f64,
                self.origin[2] + hi[b + 2] as f64 + lo[b + 2] as f64,
            ];
        }
        Ok(())
    }

    pub fn read_positions(&self) -> Result<Vec<[f64; 3]>, String> {
        let mut out = Vec::new();
        self.read_positions_into(&mut out)?;
        Ok(out)
    }

    /// Reads deformed vertex positions paired with displacement magnitude `||x - x0||` [m]
    /// directly in `f32` without intermediate `Vec<[f64; 3]>` allocation.
    pub fn read_positions_with_disp(&self) -> Result<Vec<[f32; 4]>, String> {
        let raw: Vec<f32> = HostStaging::read_typed(&self.client, self.pos_h.clone())?;
        let nv = self.problem.num_verts();
        let (hi, lo) = raw.split_at(3 * nv);
        let mut out = Vec::with_capacity(nv);
        for i in 0..nv {
            let b = i * 3;
            let r = self.problem.rest_pos[i];
            let rx = (hi[b] as f64 + lo[b] as f64) - (r[0] - self.origin[0]);
            let ry = (hi[b + 1] as f64 + lo[b + 1] as f64) - (r[1] - self.origin[1]);
            let rz = (hi[b + 2] as f64 + lo[b + 2] as f64) - (r[2] - self.origin[2]);
            let dx = rx as f32;
            let dy = ry as f32;
            let dz = rz as f32;
            let disp = (dx * dx + dy * dy + dz * dz).sqrt();
            out.push([
                (self.origin[0] + hi[b] as f64 + lo[b] as f64) as f32,
                (self.origin[1] + hi[b + 1] as f64 + lo[b + 1] as f64) as f32,
                (self.origin[2] + hi[b + 2] as f64 + lo[b + 2] as f64) as f32,
                disp,
            ]);
        }
        Ok(out)
    }

    pub fn step(
        &mut self,
        dt: f64,
        gravity: [f64; 3],
        colliders: &[Collider],
        substeps_override: Option<usize>,
        iterations_override: Option<usize>,
    ) -> Result<(VbdStepStats, Vec<[f64; 6]>), String> {
        if dt <= 0.0 || !dt.is_finite() {
            return Ok((self.last_stats, vec![[0.0; 6]; colliders.len()]));
        }

        let nv = self.problem.num_verts();
        let ne = self.problem.edges.len();
        let nb = self.problem.bends.len();
        let nt = self.problem.tets.len();
        let nr = self.problem.rods.len();
        let nc = colliders.len();

        let substeps = substeps_override.unwrap_or(self.problem.config.substeps).max(1);
        let iterations = iterations_override.unwrap_or(self.problem.config.iterations).max(1);
        let h = (dt / (substeps as f64)) as f32;

        if nc > self.colliders_cap {
            self.colliders_cap = nc.next_power_of_two();
            let zeros = vec![0.0_f32; 24 * self.colliders_cap];
            self.colliders_base_h = HostStaging::upload_slice(&self.client, &zeros);
            self.colliders_h = HostStaging::upload_slice(&self.client, &zeros);
        }
        if nc > self.wrench_cap {
            self.wrench_cap = nc.next_power_of_two();
            self.readback_h = HostStaging::upload_slice(&self.client, &vec![0u32; 8 + 6 * self.wrench_cap]);
        }
        let col_ids_same =
            self.col_ids.len() == nc && self.col_ids.iter().zip(colliders.iter()).all(|(&old_id, c)| old_id == c.id);
        if !col_ids_same || nc > self.col_state_cap {
            let old_state: Vec<f32> = HostStaging::read_typed(&self.client, self.vert_state_h.clone())?;
            let new_cap = self.col_state_cap.max(nc.next_power_of_two().max(4));
            let mut new_state = vec![0.0_f32; (12 + 2 * new_cap) * nv];
            new_state[..12 * nv].copy_from_slice(&old_state[..12 * nv]);
            for (new_cid, col) in colliders.iter().enumerate() {
                let dst_k = (12 + 2 * new_cid) * nv;
                let dst_l = dst_k + nv;
                if let Some(old_cid) = self.col_ids.iter().position(|&id| id == col.id) {
                    let src_k = (12 + 2 * old_cid) * nv;
                    let src_l = src_k + nv;
                    new_state[dst_k..dst_k + nv].copy_from_slice(&old_state[src_k..src_k + nv]);
                    new_state[dst_l..dst_l + nv].copy_from_slice(&old_state[src_l..src_l + nv]);
                }
            }
            self.col_state_cap = new_cap;
            self.col_ids = colliders.iter().map(|c| c.id).collect();
            self.vert_state_h = HostStaging::upload_slice(&self.client, &new_state);
        }
        let vert_state_len = (12 + 2 * self.col_state_cap) * nv;
        let readback_len = 8 + 6 * nc;
        self.readback_init_buf.resize(readback_len, 0);
        self.readback_init_buf.fill(0);
        self.readback_init_buf[7] = if nt > 0 { 1.0e30_f32 } else { 1.0_f32 }.to_bits();
        HostStaging::write_bytes(&self.client, &self.readback_h, u32::as_bytes(&self.readback_init_buf));

        let has_edges = ne > 0;
        let has_bends = nb > 0;
        let has_tets = nt > 0;
        let tet_cache_len = if has_tets { 96usize } else { 1usize };
        let has_rods = nr > 0;
        let has_floor = self.problem.config.floor_z.is_finite();
        let has_self_collision = self.problem.config.self_collision;
        let (fz_hi, fz_lo) = if has_floor {
            let fz_rel = self.problem.config.floor_z - self.origin[2];
            let hi = fz_rel as f32;
            let lo = (fz_rel - hi as f64) as f32;
            (hi, lo)
        } else {
            (-1.0e20_f32, 0.0_f32)
        };

        let mu = self.problem.mu as f32;
        let lam_nh = self.problem.lam_nh as f32;
        let damping = self.problem.config.damping as f32;
        let friction = self.problem.config.friction as f32;
        let margin = self.problem.contact_margin as f32;
        let d_hat_f64 = self.problem.config.contact_thickness.max(1e-4);
        let d_hat = d_hat_f64 as f32;
        let k_pen_base = self.problem.k_pen_base as f32;
        let k_pen_max = self.problem.k_pen_max as f32;

        let (nv_count, nv_dim) = linear_dispatch_64(nv as u32);
        let (nt_count, nt_dim) = linear_dispatch_64((nt.max(1)) as u32);
        self.col_buf.resize(24 * nc.max(1), 0.0_f32);

        let mut off_sc_list = (nv + 1) as u32;
        let mut off_sc_pairs = (nv + 2) as u32;
        if has_self_collision {
            // Inflate broadphase detection radius slightly so building once per macro step covers
            // all substeps without substep-level GPU->CPU pipeline stalls.
            self.refresh_pos_read_buf()?;
            build_self_contacts_into(
                &self.problem,
                &self.pos_read_buf,
                3.0 * d_hat_f64,
                &mut self.sc_scratch,
                &mut self.sc_list,
            );
            let (o_list, o_pairs) = self.sc_list.pack_gpu_u32_into(&mut self.sc_pack_buf);
            off_sc_list = o_list;
            off_sc_pairs = o_pairs;
            if self.sc_pack_buf.len() > self.sc_u32_cap {
                self.sc_u32_cap = self.sc_pack_buf.len().next_power_of_two();
                let mut padded = vec![0u32; self.sc_u32_cap];
                padded[..self.sc_pack_buf.len()].copy_from_slice(&self.sc_pack_buf);
                self.sc_u32_h = HostStaging::upload_slice(&self.client, &padded);
            } else {
                HostStaging::write_bytes(&self.client, &self.sc_u32_h, u32::as_bytes(&self.sc_pack_buf));
            }
        }

        let any_moving_col = nc > 0 && colliders.iter().any(|c| vnorm(c.vel) > 0.0 || vnorm(c.angvel) > 0.0);
        if nc > 0 {
            pack_colliders_base(colliders, self.origin, &mut self.col_buf);
            let dst = if any_moving_col { &self.colliders_base_h } else { &self.colliders_h };
            HostStaging::write_bytes(&self.client, dst, f32::as_bytes(&self.col_buf[..24 * nc]));
        }
        let (nc_count, nc_dim) = linear_dispatch_64((nc.max(1)) as u32);

        for sub in 0..substeps {
            if any_moving_col {
                let t_sub = ((sub + 1) as f32) * h;
                unsafe {
                    vbd_advance_colliders_kernel::launch_unchecked(
                        &self.client,
                        nc_count.clone(),
                        nc_dim,
                        BufferArg::from_raw_parts(self.colliders_base_h.clone(), 24 * self.colliders_cap),
                        BufferArg::from_raw_parts(self.colliders_h.clone(), 24 * self.colliders_cap),
                        nc as u32,
                        t_sub,
                    );
                }
            }

            unsafe {
                vbd_init_substep_kernel::launch_unchecked(
                    &self.client,
                    nv_count.clone(),
                    nv_dim,
                    BufferArg::from_raw_parts(self.du_h.clone(), (3 * nv).max(3)),
                    BufferArg::from_raw_parts(self.vert_state_h.clone(), vert_state_len),
                    BufferArg::from_raw_parts(self.vert_static_h.clone(), 8 * nv),
                    nv as u32,
                    nc as u32,
                    h,
                    gravity[0] as f32,
                    gravity[1] as f32,
                    gravity[2] as f32,
                    k_pen_base,
                );
            }

            if has_tets {
                unsafe {
                    vbd_prep_tets_kernel::launch_unchecked(
                        &self.client,
                        nt_count.clone(),
                        nt_dim,
                        BufferArg::from_raw_parts(self.pos_h.clone(), 6 * nv),
                        BufferArg::from_raw_parts(self.topo_u32_h.clone(), self.topo_len),
                        BufferArg::from_raw_parts(self.elem_f32_h.clone(), self.elem_len),
                        nv as u32,
                        nt as u32,
                        self.off_t_verts,
                        self.off_t_rest,
                        self.off_t_cprev,
                    );
                }
            }

            for _it in 0..iterations {
                for color in 0..self.problem.coloring.num_colors {
                    let c0 = self.problem.coloring.color_offsets[color];
                    let c1 = self.problem.coloring.color_offsets[color + 1];
                    let c_cnt = c1 - c0;
                    if c_cnt == 0 {
                        continue;
                    }
                    let (cc_count, cc_dim) = linear_dispatch_64(c_cnt);
                    unsafe {
                        vbd_color_step_kernel::launch_unchecked(
                            &self.client,
                            cc_count,
                            cc_dim,
                            BufferArg::from_raw_parts(self.du_h.clone(), (3 * nv).max(3)),
                            BufferArg::from_raw_parts(self.pos_h.clone(), 6 * nv),
                            BufferArg::from_raw_parts(self.vert_state_h.clone(), vert_state_len),
                            BufferArg::from_raw_parts(self.vert_static_h.clone(), 8 * nv),
                            BufferArg::from_raw_parts(self.topo_u32_h.clone(), self.topo_len),
                            BufferArg::from_raw_parts(self.elem_f32_h.clone(), self.elem_len),
                            BufferArg::from_raw_parts(self.colliders_h.clone(), 24 * self.colliders_cap),
                            BufferArg::from_raw_parts(self.sc_u32_h.clone(), self.sc_u32_cap),
                            self.off_color_verts + c0,
                            c_cnt,
                            nv as u32,
                            nc as u32,
                            self.off_v_edge_list,
                            self.off_e_verts,
                            self.off_v_bend_off,
                            self.off_v_bend_list,
                            self.off_b_verts,
                            self.off_v_tet_off,
                            self.off_v_tet_list,
                            self.off_t_verts,
                            self.off_v_rod_off,
                            self.off_v_rod_list,
                            self.off_r_verts,
                            self.off_b_props,
                            self.off_t_rest,
                            self.off_t_cprev,
                            self.off_r_props,
                            off_sc_list,
                            off_sc_pairs,
                            h,
                            mu,
                            lam_nh,
                            damping,
                            friction,
                            fz_hi,
                            fz_lo,
                            margin,
                            d_hat,
                            has_edges,
                            has_bends,
                            has_tets,
                            tet_cache_len,
                            has_rods,
                            has_floor,
                            has_self_collision,
                        );
                    }
                }
            }

            let is_last = sub + 1 == substeps;
            unsafe {
                vbd_post_substep_kernel::launch_unchecked(
                    &self.client,
                    nv_count.clone(),
                    nv_dim,
                    BufferArg::from_raw_parts(self.pos_h.clone(), 6 * nv),
                    BufferArg::from_raw_parts(self.pos_next_h.clone(), 6 * nv),
                    BufferArg::from_raw_parts(self.du_h.clone(), (3 * nv).max(3)),
                    BufferArg::from_raw_parts(self.vert_state_h.clone(), vert_state_len),
                    BufferArg::from_raw_parts(self.vert_static_h.clone(), 8 * nv),
                    BufferArg::from_raw_parts(self.colliders_h.clone(), 24 * self.colliders_cap),
                    BufferArg::from_raw_parts(self.sc_u32_h.clone(), self.sc_u32_cap),
                    BufferArg::from_raw_parts(self.readback_h.clone(), 8 + 6 * self.wrench_cap),
                    nv as u32,
                    nc as u32,
                    off_sc_list,
                    off_sc_pairs,
                    h,
                    friction,
                    fz_hi,
                    fz_lo,
                    margin,
                    d_hat,
                    k_pen_base,
                    k_pen_max,
                    has_floor,
                    has_self_collision,
                    is_last,
                );
            }
            std::mem::swap(&mut self.pos_h, &mut self.pos_next_h);
        }

        let max_elem = ne.max(nb).max(nt).max(nr).max(1) as u32;
        let (em_count, em_dim) = linear_dispatch_64(max_elem);
        unsafe {
            vbd_elem_metrics_kernel::launch_unchecked(
                &self.client,
                em_count,
                em_dim,
                BufferArg::from_raw_parts(self.pos_h.clone(), 6 * nv),
                BufferArg::from_raw_parts(self.topo_u32_h.clone(), self.topo_len),
                BufferArg::from_raw_parts(self.elem_f32_h.clone(), self.elem_len),
                BufferArg::from_raw_parts(self.readback_h.clone(), 8 + 6 * self.wrench_cap),
                nv as u32,
                ne as u32,
                nb as u32,
                nt as u32,
                nr as u32,
                self.off_e_verts,
                self.off_b_verts,
                self.off_t_verts,
                self.off_r_verts,
                self.off_b_props,
                self.off_t_rest,
                self.off_r_props,
                mu,
                lam_nh,
            );
        }

        let rb_bits: Vec<u32> = HostStaging::read_typed(&self.client, self.readback_h.clone())?;
        let ke = f32::from_bits(rb_bits[0]) as f64;
        let mx = f32::from_bits(rb_bits[1]) as f64;
        let my = f32::from_bits(rb_bits[2]) as f64;
        let mz = f32::from_bits(rb_bits[3]) as f64;
        let tm = f32::from_bits(rb_bits[4]) as f64;
        let max_disp = f32::from_bits(rb_bits[5]) as f64;
        let pe = f32::from_bits(rb_bits[6]) as f64;
        let min_det_f = f32::from_bits(rb_bits[7]) as f64;
        let com = if tm > 0.0 {
            [self.origin[0] + mx / tm, self.origin[1] + my / tm, self.origin[2] + mz / tm]
        } else {
            self.origin
        };

        self.last_stats =
            VbdStepStats {
                vertex_count: nv,
                kinetic_energy: ke,
                elastic_energy: pe,
                com,
                max_disp,
                min_det_f,
                dissipation_power: 0.0,
            };

        let mut wrenches = vec![[0.0; 6]; nc];
        if nc > 0 {
            let inv_sub = 1.0 / (substeps as f64);
            for cid in 0..nc {
                let wb = 8 + cid * 6;
                for k in 0..6 {
                    wrenches[cid][k] = (f32::from_bits(rb_bits[wb + k]) as f64) * inv_sub;
                }
            }
        }

        Ok((self.last_stats, wrenches))
    }
}

/// Self-test verifying GPU/CPU VBD cloth drape and Neo-Hookean soft-cube floor bounce.
pub fn run_selftest(require_device: bool) -> Result<(), String> {
    use crate::constraints::{BodyKind, PinMode, VbdConfig};
    use crate::cpu::CpuVbdSolver;

    let runtimes = available_runtimes();
    let devices = enumerate_devices()?;
    println!("omp-vbd v{} --selftest: runtimes=[{}], devices={}", crate::VERSION, runtimes.join(","), devices.len());

    if devices.is_empty() {
        if require_device {
            return Err("no compute device found (--require-device set)".into());
        }
        eprintln!("omp-vbd --selftest: no GPU device found; running CPU VBD verification only.");
    }

    let cloth_cfg = VbdConfig {
        kind: BodyKind::Cloth,
        dims: [1.0, 1.0, 0.002],
        pos: [0.0, 0.0, 1.0],
        nx: 6,
        ny: 6,
        nz: 1,
        rho: 400.0,
        young: 1.0e5,
        nu: 0.3,
        bending: 1.0e-3,
        damping: 0.05,
        substeps: 4,
        iterations: 10,
        pin_mode: PinMode::BothEnds,
        friction: 0.3,
        floor_z: -10.0,
        self_collision: false,
        contact_thickness: 0.008,
    };

    let cube_cfg = VbdConfig {
        kind: BodyKind::SoftTet,
        dims: [0.2, 0.2, 0.2],
        pos: [0.0, 0.0, 0.25],
        nx: 2,
        ny: 2,
        nz: 2,
        rho: 1000.0,
        young: 2.0e4,
        nu: 0.35,
        bending: 0.0,
        damping: 1.0e-4,
        substeps: 6,
        iterations: 12,
        pin_mode: PinMode::None,
        friction: 0.3,
        floor_z: 0.0,
        self_collision: false,
        contact_thickness: 0.008,
    };

    // Always verify CPU reference first
    let mut cpu_cloth = CpuVbdSolver::new(VbdProblem::from_config(&cloth_cfg)?);
    let mut cpu_cloth_st = cpu_cloth.stats();
    for _ in 0..120 {
        cpu_cloth_st = cpu_cloth.step(0.01, [0.0, 0.0, -9.81], &[], None, None)?.0;
    }
    let cpu_sag = 1.0 - cpu_cloth.pos.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
    assert!(cpu_sag > 0.01 && cpu_sag < 0.6);
    println!(
        "  [PASS] CPU cloth drape: sag={cpu_sag:.4} m, KE={:.3e} J, PE={:.4} J",
        cpu_cloth_st.kinetic_energy, cpu_cloth_st.elastic_energy
    );

    let mut cpu_cube = CpuVbdSolver::new(VbdProblem::from_config(&cube_cfg)?);
    let mut cpu_min_det = f64::INFINITY;
    for _ in 0..60 {
        let st = cpu_cube.step(0.01, [0.0, 0.0, -9.81], &[], None, None)?.0;
        cpu_min_det = cpu_min_det.min(st.min_det_f);
    }
    assert!(cpu_min_det > 0.2);
    println!("  [PASS] CPU Neo-Hookean cube floor bounce: min_det_F={cpu_min_det:.4}");

    // Test every enumerated device
    for dev in &devices {
        let t0 = Instant::now();
        let mut gpu_cloth = GpuVbdSolver::new(VbdProblem::from_config(&cloth_cfg)?, dev.clone())?;
        let mut g_st = gpu_cloth.stats();
        for _ in 0..120 {
            g_st = gpu_cloth.step(0.01, [0.0, 0.0, -9.81], &[], None, None)?.0;
        }
        let g_pos = gpu_cloth.read_positions()?;
        let g_sag = 1.0 - g_pos.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        if (g_sag - cpu_sag).abs() > 0.015 {
            return Err(format!(
                "device {} ({}) cloth sag mismatch vs CPU: gpu={g_sag:.4}, cpu={cpu_sag:.4}",
                dev.id, dev.name
            ));
        }

        let mut gpu_cube = GpuVbdSolver::new(VbdProblem::from_config(&cube_cfg)?, dev.clone())?;
        let mut g_min_det = f64::INFINITY;
        let mut g_cube_st = gpu_cube.stats();
        for _ in 0..60 {
            g_cube_st = gpu_cube.step(0.01, [0.0, 0.0, -9.81], &[], None, None)?.0;
            g_min_det = g_min_det.min(g_cube_st.min_det_f);
        }
        if g_min_det <= 0.2 || !g_cube_st.com[2].is_finite() {
            return Err(format!(
                "device {} ({}) Neo-Hookean cube bounce unstable: min_det={g_min_det}",
                dev.id, dev.name
            ));
        }

        println!(
            "  [PASS] Device[{}] {} ({}/{}) cloth_sag={g_sag:.4}m (KE={:.2e}J) cube_min_det={g_min_det:.4} in {:.1} ms",
            dev.id,
            dev.name,
            dev.runtime.as_str(),
            dev.backend.as_str(),
            g_st.kinetic_energy,
            t0.elapsed().as_secs_f64() * 1e3
        );
    }

    println!("omp-vbd --selftest: ALL CHECKS PASSED");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::{BodyKind, ColliderKind, PinMode, VbdConfig};
    use crate::cpu::CpuVbdSolver;

    #[test]
    fn gpu_cpu_cloth_drape_and_pinch_carry_are_shift_invariant() {
        let devices = enumerate_devices().unwrap_or_default();
        let Some(dev) = devices.into_iter().find(|d| d.is_gpu) else {
            return;
        };

        for &z0 in &[0.0_f64, 1.0, 5.0, 20.0] {
            let cloth_cfg = VbdConfig {
                kind: BodyKind::Cloth,
                dims: [0.6, 0.6, 0.002],
                pos: [0.0, 0.0, z0 + 0.22],
                nx: 8,
                ny: 8,
                nz: 1,
                rho: 400.0,
                young: 5.0e4,
                nu: 0.3,
                bending: 5.0e-4,
                damping: 0.005,
                substeps: 4,
                iterations: 10,
                pin_mode: PinMode::None,
                friction: 0.35,
                floor_z: z0 - 0.5,
                self_collision: false,
                contact_thickness: 0.008,
            };
            let sphere = Collider {
                id: 1,
                kind: ColliderKind::Sphere,
                pos: [0.0, 0.0, z0],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.0; 3],
                angvel: [0.0; 3],
                dims: [0.18, 0.0, 0.0],
                friction: 0.45,
            };
            let mut cpu = CpuVbdSolver::new(VbdProblem::from_config(&cloth_cfg).unwrap());
            let mut gpu = GpuVbdSolver::new(VbdProblem::from_config(&cloth_cfg).unwrap(), dev.clone()).unwrap();
            let mut cpu_st = cpu.stats();
            let mut gpu_st = gpu.stats();
            let mut cpu_w = vec![[0.0; 6]];
            let mut gpu_w = vec![[0.0; 6]];
            for _ in 0..80 {
                (cpu_st, cpu_w) = cpu.step(0.005, [0.0, 0.0, -9.81], &[sphere], None, None).unwrap();
                (gpu_st, gpu_w) = gpu.step(0.005, [0.0, 0.0, -9.81], &[sphere], None, None).unwrap();
            }
            let com_err = ((gpu_st.com[2] - z0) - (cpu_st.com[2] - z0)).abs();
            assert!(
                com_err < 1.0e-3,
                "z0={z0}: cloth com_z mismatch gpu={} cpu={}",
                gpu_st.com[2] - z0,
                cpu_st.com[2] - z0
            );
            let fz_err = (gpu_w[0][2] - cpu_w[0][2]).abs() / cpu_w[0][2].abs().max(1.0);
            assert!(fz_err < 1.0e-3, "z0={z0}: cloth rigid_fz mismatch gpu={} cpu={}", gpu_w[0][2], cpu_w[0][2]);

            let tet_cfg = VbdConfig {
                kind: BodyKind::SoftTet,
                dims: [0.10, 0.10, 0.10],
                pos: [0.0, 0.0, z0 + 0.05],
                nx: 2,
                ny: 2,
                nz: 2,
                rho: 1000.0,
                young: 2.0e4,
                nu: 0.3,
                bending: 0.0,
                damping: 0.02,
                substeps: 4,
                iterations: 12,
                pin_mode: PinMode::None,
                friction: 0.8,
                floor_z: z0,
                self_collision: false,
                contact_thickness: 0.008,
            };
            let mut jaw_l = Collider {
                id: 10,
                kind: ColliderKind::Box,
                pos: [-0.072, 0.0, z0 + 0.05],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.06, 0.0, 0.0],
                angvel: [0.0; 3],
                dims: [0.04, 0.16, 0.16],
                friction: 0.8,
            };
            let mut jaw_r = Collider {
                id: 20,
                kind: ColliderKind::Box,
                pos: [0.072, 0.0, z0 + 0.05],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [-0.06, 0.0, 0.0],
                angvel: [0.0; 3],
                dims: [0.04, 0.16, 0.16],
                friction: 0.8,
            };
            let mut cpu_tet = CpuVbdSolver::new(VbdProblem::from_config(&tet_cfg).unwrap());
            let mut gpu_tet = GpuVbdSolver::new(VbdProblem::from_config(&tet_cfg).unwrap(), dev.clone()).unwrap();
            let mut cpu_tst = cpu_tet.stats();
            let mut gpu_tst = gpu_tet.stats();
            let mut cpu_tw = vec![[0.0; 6]; 2];
            let mut gpu_tw = vec![[0.0; 6]; 2];
            for step in 0..80 {
                if step >= 40 {
                    jaw_l.vel = [0.0, 0.0, 0.2];
                    jaw_r.vel = [0.0, 0.0, 0.2];
                }
                (cpu_tst, cpu_tw) = cpu_tet.step(0.005, [0.0, 0.0, -9.81], &[jaw_l, jaw_r], None, None).unwrap();
                (gpu_tst, gpu_tw) = gpu_tet.step(0.005, [0.0, 0.0, -9.81], &[jaw_l, jaw_r], None, None).unwrap();
                jaw_l.pos = vadd(jaw_l.pos, vscale(jaw_l.vel, 0.005));
                jaw_r.pos = vadd(jaw_r.pos, vscale(jaw_r.vel, 0.005));
            }
            let tet_com_err = ((gpu_tst.com[2] - z0) - (cpu_tst.com[2] - z0)).abs();
            assert!(
                tet_com_err < 1.0e-3,
                "z0={z0}: softtet com_z mismatch gpu={} cpu={}",
                gpu_tst.com[2] - z0,
                cpu_tst.com[2] - z0
            );
            let tet_fz_err = ((gpu_tw[0][2] + gpu_tw[1][2]) - (cpu_tw[0][2] + cpu_tw[1][2])).abs()
                / (cpu_tw[0][2] + cpu_tw[1][2]).abs().max(1.0);
            assert!(
                tet_fz_err < 1.0e-3,
                "z0={z0}: softtet fz mismatch gpu={} cpu={}",
                gpu_tw[0][2] + gpu_tw[1][2],
                cpu_tw[0][2] + cpu_tw[1][2]
            );
        }
    }

    fn two_sum_host(a: f32, b: f32) -> (f32, f32) {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        (s, e)
    }

    fn accum_hi_lo_host(hi: f32, lo: f32, delta: f32) -> (f32, f32) {
        let (s, e1) = two_sum_host(hi, delta);
        two_sum_host(s, lo + e1)
    }

    /// Host mirror of `vbd_advance_colliders_kernel` for parity regression testing.
    fn advance_collider_pose_host_f32(base: &[f32; 24], t_sub: f32) -> [f32; 24] {
        let mut out = *base;
        let (cx_hi, cx_lo) = accum_hi_lo_host(base[0], base[18], base[7] * t_sub);
        let (cy_hi, cy_lo) = accum_hi_lo_host(base[1], base[19], base[8] * t_sub);
        let (cz_hi, cz_lo) = accum_hi_lo_host(base[2], base[20], base[9] * t_sub);
        out[0] = cx_hi;
        out[1] = cy_hi;
        out[2] = cz_hi;
        out[18] = cx_lo;
        out[19] = cy_lo;
        out[20] = cz_lo;

        let (qw0, qx0, qy0, qz0) = (base[3], base[4], base[5], base[6]);
        let (wx, wy, wz) = (base[10], base[11], base[12]);
        if t_sub != 0.0_f32 {
            let w2 = wx * wx + wy * wy + wz * wz;
            if w2 > 1.0e-20_f32 {
                let wn = w2.sqrt();
                let half_th = 0.5_f32 * wn * t_sub;
                let c = if half_th.abs() < 1.0e-3_f32 {
                    let h2 = half_th * half_th;
                    1.0_f32 - 0.5_f32 * h2
                } else {
                    half_th.cos()
                };
                let s_over_w = if half_th.abs() < 1.0e-3_f32 {
                    let h2 = half_th * half_th;
                    0.5_f32 * t_sub * (1.0_f32 - h2 / 6.0_f32)
                } else {
                    half_th.sin() / wn
                };
                let (dqw, dqx, dqy, dqz) = (c, s_over_w * wx, s_over_w * wy, s_over_w * wz);
                let nqw = dqw * qw0 - dqx * qx0 - dqy * qy0 - dqz * qz0;
                let nqx = dqw * qx0 + dqx * qw0 + dqy * qz0 - dqz * qy0;
                let nqy = dqw * qy0 - dqx * qz0 + dqy * qw0 + dqz * qx0;
                let nqz = dqw * qz0 + dqx * qy0 - dqy * qx0 + dqz * qw0;
                let inv_q = 1.0_f32 / (nqw * nqw + nqx * nqx + nqy * nqy + nqz * nqz).sqrt().max(1.0e-12_f32);
                out[3] = nqw * inv_q;
                out[4] = nqx * inv_q;
                out[5] = nqy * inv_q;
                out[6] = nqz * inv_q;
            }
        }
        out
    }

    #[test]
    fn vbd_kinematic_collider_advance_matches_host_f64() {
        let origin = [1000.0, -500.0, 2500.0];
        let colliders = [
            // Static
            Collider {
                id: 1,
                kind: ColliderKind::Box,
                pos: [1000.25, -499.75, 2500.1],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.0; 3],
                angvel: [0.0; 3],
                dims: [0.1, 0.2, 0.3],
                friction: 0.5,
            },
            // Small angular velocity (Taylor branch) + translation
            Collider {
                id: 2,
                kind: ColliderKind::Sphere,
                pos: [1001.5, -500.2, 2499.8],
                quat: [0.9238795325, 0.0, 0.3826834324, 0.0],
                vel: [1.25, -0.75, 0.4],
                angvel: [1e-4, -2e-4, 1.5e-4],
                dims: [0.15, 0.0, 0.0],
                friction: 0.3,
            },
            // Large angular velocity (sin/cos branch) + translation
            Collider {
                id: 3,
                kind: ColliderKind::Cylinder,
                pos: [999.1, -498.9, 2501.2],
                quat: [0.5, 0.5, -0.5, 0.5],
                vel: [-2.0, 3.5, -1.2],
                angvel: [12.0, -7.5, 18.0],
                dims: [0.08, 0.25, 2.0],
                friction: 0.8,
            },
        ];
        let mut packed = vec![0.0_f32; 24 * colliders.len()];
        pack_colliders_base(&colliders, origin, &mut packed);

        let dt = 0.02_f64;
        let substeps = 16usize;
        let h = (dt / (substeps as f64)) as f32;
        for sub in 0..substeps {
            let t_sub_f32 = ((sub + 1) as f32) * h;
            let t_sub_f64 = ((sub + 1) as f64) * (h as f64);
            for (cid, col) in colliders.iter().enumerate() {
                let mut base = [0.0_f32; 24];
                base.copy_from_slice(&packed[cid * 24..(cid + 1) * 24]);
                let adv = advance_collider_pose_host_f32(&base, t_sub_f32);

                let p_ref = vadd(col.pos, vscale(col.vel, t_sub_f64));
                let q_ref = quat_advance_f64(col.quat, col.angvel, t_sub_f64);
                for a in 0..3 {
                    let got_rel = (adv[a] as f64) + (adv[18 + a] as f64);
                    let exp_rel = p_ref[a] - origin[a];
                    assert!(
                        (got_rel - exp_rel).abs() < 1e-5,
                        "cid={cid} sub={sub} axis={a}: got={got_rel} exp={exp_rel}"
                    );
                }
                let q_dot = (adv[3] as f64) * q_ref[0]
                    + (adv[4] as f64) * q_ref[1]
                    + (adv[5] as f64) * q_ref[2]
                    + (adv[6] as f64) * q_ref[3];
                assert!((1.0 - q_dot.abs()) < 1e-6, "cid={cid} sub={sub}: quat mismatch dot={q_dot}");
            }
        }
    }

    #[test]
    fn device_ranking_vram_and_cache_helpers() {
        let mk = |id, runtime, backend, is_gpu, is_discrete, memory_mb| DeviceInfo {
            id,
            runtime,
            backend,
            runtime_index: id,
            memory_mb,
            compute_units: 0,
            is_gpu,
            is_discrete,
            name: format!("Dev {id}"),
            wgpu_selector: None,
        };
        let devs = vec![
            mk(0, RuntimeKind::Wgpu, BackendKind::Cpu, false, false, 65536),
            mk(1, RuntimeKind::Wgpu, BackendKind::Vulkan, true, false, 16384),
            mk(2, RuntimeKind::Wgpu, BackendKind::Vulkan, true, true, 8192),
            mk(3, RuntimeKind::Wgpu, BackendKind::Vulkan, true, true, 24576),
        ];
        assert_eq!(select_best_device_from(&devs, -1).unwrap().id, 3);
        let cpu_only = vec![mk(0, RuntimeKind::Wgpu, BackendKind::Cpu, false, false, 4096)];
        assert!(select_best_device_from(&cpu_only, -1).is_err());

        let gib = 1024_u64 * 1024 * 1024;
        assert_eq!(select_vulkan_vram_bytes(&[(24 * gib, 0x1)], true), Some(24 * gib));
        assert_eq!(select_dx12_vram_bytes(24 * gib, 32 * gib, true), Some(24 * gib));
        assert_eq!(vram_fallback_from_limit_mb(24 * gib), 24 * 1024);
        assert_eq!(vram_fallback_from_limit_mb(1_u64 << 52), 4096);

        let tmp = PathBuf::from("/tmp");
        let (p, explicit) = resolve_cubecl_cache_dir_from(Some("/tmp/my_cache"), None, None, None, &tmp);
        assert_eq!(p, PathBuf::from("/tmp/my_cache"));
        assert!(explicit);
    }
}
