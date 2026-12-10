//! CubeCL `0.11.4` GPU runtime discovery, client setup, capability probing, and host staging
//! across `wgpu` (Metal / Vulkan / DX12 / GL / CPU) and CUDA.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, OnceLock};

use cubecl::Device;
use cubecl::bytes::Bytes;
use cubecl::features::AtomicUsage;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{
    AutoGraphicsApi, MemoryConfiguration, RuntimeOptions, WgpuBackend, WgpuDevice, WgpuDeviceKind,
    WgpuInitError, try_init_setup,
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
        cudarc::driver::result::device::get_count()
            .map(|count| count > 0)
            .unwrap_or(false)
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
            let max_workgroups_per_dim = query_grid_dim(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
            )
            .min(query_grid_dim(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
            ))
            .min(query_grid_dim(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
            ));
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

static INITIALIZED_WGPU: OnceLock<Mutex<HashSet<WgpuDevice>>> = OnceLock::new();

/// Selects a device (`device_id < 0` picks the best GPU, preferring CUDA -> discrete -> integrated).
pub fn select_device(devices: &[DeviceInfo], device_id: i32, require_gpu: bool) -> Result<DeviceInfo, String> {
    if devices.is_empty() {
        return Err("no CubeCL compute device available".into());
    }
    if device_id >= 0 {
        let idx = device_id as usize;
        let dev = devices
            .get(idx)
            .ok_or_else(|| format!("invalid compute device id {device_id} ({} available)", devices.len()))?;
        if require_gpu && !dev.is_gpu {
            return Err(format!("device {device_id} ({}) is not a GPU", dev.name));
        }
        return Ok(dev.clone());
    }
    let mut candidates: Vec<&DeviceInfo> = devices
        .iter()
        .filter(|d| !require_gpu || d.is_gpu)
        .collect();
    if candidates.is_empty() {
        return Err("no GPU device available".into());
    }
    candidates.sort_by_key(|d| {
        (
            u8::from(d.is_gpu),
            u8::from(d.runtime == RuntimeKind::Cuda),
            u8::from(d.is_discrete),
            d.memory_mb,
        )
    });
    Ok((*candidates.last().unwrap()).clone())
}

pub fn init_client(dev: &DeviceInfo) -> Result<Client, String> {
    match dev.runtime {
        RuntimeKind::Wgpu => init_wgpu_client(dev),
        RuntimeKind::Cuda => init_cuda_client(dev),
    }
}

fn init_wgpu_client(dev: &DeviceInfo) -> Result<Client, String> {
    let (kind, backend) = dev
        .wgpu_selector
        .clone()
        .ok_or_else(|| format!("device {} ({}) has no wgpu selector", dev.id, dev.name))?;
    let wgpu_dev = WgpuDevice::new(kind).on(backend);

    let set = INITIALIZED_WGPU.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = set
        .lock()
        .map_err(|_| "wgpu init registry mutex poisoned".to_string())?;

    if !guard.contains(&wgpu_dev) {
        let opts = RuntimeOptions {
            memory_config: MemoryConfiguration::ExclusivePages,
            ..Default::default()
        };
        let setup_res = catch_unwind(AssertUnwindSafe(|| {
            try_init_setup::<AutoGraphicsApi>(&wgpu_dev, opts)
        }));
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

    catch_unwind(AssertUnwindSafe(|| Device::Wgpu(wgpu_dev).client())).map_err(|_| {
        format!("wgpu client creation panicked for {} ({})", dev.id, dev.name)
    })
}

#[cfg(not(target_os = "macos"))]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    if !cuda_available() {
        return Err(format!("CUDA driver unavailable for {} ({})", dev.id, dev.name));
    }
    let idx = dev.runtime_index;
    catch_unwind(AssertUnwindSafe(|| {
        Device::Cuda(cubecl::device::CudaDevice::new(idx)).client()
    }))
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
        let bytes = client
            .read_one(handle)
            .map(|b| b.to_vec())
            .map_err(|e| format!("device read_one failed: {e:?}"))?;
        Ok(T::from_bytes(&bytes).to_vec())
    }
}
