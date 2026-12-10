//! Cross-vendor CubeCL `0.11.4` (`wgpu` Metal/Vulkan/DX12 and `cuda`) GPU backend for
//! Unified Vertex Block Descent (VBD / AVBD) over graph-colored independent vertex sets.
//!
//! Zero atomics are used inside solver color iterations; a single atomic CAS pass at the end
//! of each substep accumulates contact reaction wrenches on coupled rigid-body colliders.

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use cubecl::Device;
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{
    AutoGraphicsApi, MemoryConfiguration, RuntimeOptions, WgpuBackend, WgpuDevice, WgpuDeviceKind,
    WgpuInitError, try_init_setup,
};
use serde::{Deserialize, Serialize};

use crate::constraints::{
    Collider, VbdProblem, VbdStepStats, build_self_contacts, vadd, vnorm, vscale,
};

const VBD_WORKGROUP: u32 = 64;
const VBD_MAX_GRID_X: u32 = 32768;

#[inline]
fn linear_dispatch_64(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(VBD_WORKGROUP).max(1);
    let gx = n_groups.min(VBD_MAX_GRID_X);
    let gy = n_groups.div_ceil(VBD_MAX_GRID_X);
    (
        CubeCount::Static(gx, gy, 1),
        CubeDim::new_1d(VBD_WORKGROUP),
    )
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
        cudarc::driver::result::device::get_count()
            .map(|c| c > 0)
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
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
        let mut type_counts: std::collections::HashMap<(wgpu::Backend, wgpu::DeviceType), usize> =
            std::collections::HashMap::new();

        for (wgpu_idx, adapter) in adapters.iter().enumerate() {
            let info = adapter.get_info();
            let Some(wgpu_backend) = map_wgpu_backend(info.backend) else {
                continue;
            };
            let type_ord = {
                let e = type_counts
                    .entry((info.backend, info.device_type))
                    .or_insert(0);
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
            let limits = adapter.limits();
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
                return Err(format!(
                    "wgpu init failed for device {} ({}): {err}",
                    dev.id, dev.name
                ));
            }
            Err(_) => {
                return Err(format!(
                    "wgpu init panicked for device {} ({})",
                    dev.id, dev.name
                ));
            }
        }
    }
    drop(guard);

    catch_unwind(AssertUnwindSafe(|| Device::Wgpu(wgpu_dev).client())).map_err(|_| {
        format!(
            "wgpu client creation panicked for device {} ({})",
            dev.id, dev.name
        )
    })
}

#[cfg(not(target_os = "macos"))]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    if !cuda_available() {
        return Err(format!(
            "CUDA driver unavailable for device {} ({})",
            dev.id, dev.name
        ));
    }
    let idx = dev.runtime_index;
    catch_unwind(AssertUnwindSafe(|| {
        Device::Cuda(cubecl::device::CudaDevice::new(idx)).client()
    }))
    .map_err(|_| {
        format!(
            "CUDA client init failed for device {} ({})",
            dev.id, dev.name
        )
    })
}

#[cfg(target_os = "macos")]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    Err(format!(
        "CUDA runtime not compiled on macOS (device {} {})",
        dev.id, dev.name
    ))
}

pub fn select_best_device(requested_id: i32) -> Result<DeviceInfo, String> {
    let devices = enumerate_devices()?;
    if devices.is_empty() {
        return Err("no GPU or compute device found".into());
    }
    if requested_id >= 0 {
        let id = requested_id as usize;
        return devices
            .into_iter()
            .find(|d| d.id == id)
            .ok_or_else(|| format!("compute device id {requested_id} not found"));
    }
    // Prefer discrete GPU (CUDA first, then discrete wgpu), then integrated GPU, then CPU.
    let best = devices
        .into_iter()
        .max_by_key(|d| {
            let rt_score = if d.runtime == RuntimeKind::Cuda { 100 } else { 0 };
            let gpu_score = if d.is_discrete {
                50
            } else if d.is_gpu {
                25
            } else {
                0
            };
            (rt_score + gpu_score, d.memory_mb)
        })
        .ok_or_else(|| "no compute device found".to_string())?;
    if !best.is_gpu {
        return Err("no GPU compute device found (only CPU wgpu adapter available)".into());
    }
    Ok(best)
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
        let bytes = client
            .read_one(handle)
            .map(|b| b.to_vec())
            .map_err(|e| format!("device read_one failed: {e:?}"))?;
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
    (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )
}

#[cube]
fn sgn_f32(x: f32) -> f32 {
    select(x >= 0.0_f32, 1.0_f32, -1.0_f32)
}

/// Evaluates collider SDF `(phi, nx, ny, nz)` at `(px, py, pz)` for collider `cid`.
#[cube]
fn collider_sdf_cube(
    colliders: &[f32],
    cid: usize,
    px: f32,
    py: f32,
    pz: f32,
) -> (f32, f32, f32, f32) {
    let b = cid * 20usize;
    let cx = colliders[b];
    let cy = colliders[b + 1usize];
    let cz = colliders[b + 2usize];
    let qw = colliders[b + 3usize];
    let qx = colliders[b + 4usize];
    let qy = colliders[b + 5usize];
    let qz = colliders[b + 6usize];
    let kind = (colliders[b + 13usize] + 0.5_f32).floor() as u32;
    let d0 = colliders[b + 14usize];
    let d1 = colliders[b + 15usize];
    let d2 = colliders[b + 16usize];

    let rx = px - cx;
    let ry = py - cy;
    let rz = pz - cz;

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
        let mut nlx = 0.0_f32;
        let mut nly = 0.0_f32;
        let mut nlz = 0.0_f32;
        if max_q > 0.0_f32 {
            let pxp = qbx.max(0.0_f32);
            let pyp = qby.max(0.0_f32);
            let pzp = qbz.max(0.0_f32);
            let dp = (pxp * pxp + pyp * pyp + pzp * pzp).sqrt().max(1.0e-12_f32);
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
/// & strictly SPD symmetric Hessian `[h00,h11,h22,h01,h02,h12]`.
/// Returns `(fn_mag, d_pen, fcx, fcy, fcz)` where `fn_mag > 0` signals an active contact.
#[cube]
#[allow(clippy::too_many_arguments)]
fn eval_contact_cube(
    px: f32,
    py: f32,
    pz: f32,
    ppx: f32,
    ppy: f32,
    ppz: f32,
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
            let dux = (px - ppx) - h * vsx;
            let duy = (py - ppy) - h * vsy;
            let duz = (pz - ppz) - h * vsz;
            let du_n = dux * nx + duy * ny + duz * nz;
            let utx = dux - du_n * nx;
            let uty = duy - du_n * ny;
            let utz = duz - du_n * nz;
            let ut_norm = (utx * utx + uty * uty + utz * utz).sqrt();
            let eps_u = (1.0e-3_f32 * h).max(1.0e-7_f32);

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
#[allow(clippy::too_many_arguments)]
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
    let eps = 1.0e-7_f32 * tr.max(1.0_f32);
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
    pos: &mut [f32],
    vert_state: &mut [f32],
    vert_static: &[f32],
    nv: u32,
    nc: u32,
    h: f32,
    gx: f32,
    gy: f32,
    gz: f32,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(VBD_WORKGROUP) + UNIT_POS;
    if i_u32 >= nv {
        terminate!();
    }
    let i = i_u32 as usize;
    let nv_u = nv as usize;
    let i3 = i * 3usize;

    let off_pos_prev = 0usize;
    let off_vel = 3usize * nv_u;
    let off_accel = 6usize * nv_u;
    let off_y_targ = 9usize * nv_u;
    let off_floor_k = 12usize * nv_u;
    let off_self_k = 14usize * nv_u;
    let off_col_dual = 15usize * nv_u;

    let px = pos[i3];
    let py = pos[i3 + 1usize];
    let pz = pos[i3 + 2usize];
    vert_state[off_pos_prev + i3] = px;
    vert_state[off_pos_prev + i3 + 1usize] = py;
    vert_state[off_pos_prev + i3 + 2usize] = pz;

    let vx = vert_state[off_vel + i3];
    let vy = vert_state[off_vel + i3 + 1usize];
    let vz = vert_state[off_vel + i3 + 2usize];
    let h2 = h * h;

    vert_state[off_y_targ + i3] = px + h * vx + h2 * gx;
    vert_state[off_y_targ + i3 + 1usize] = py + h * vy + h2 * gy;
    vert_state[off_y_targ + i3 + 2usize] = pz + h * vz + h2 * gz;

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
        pos[i3] = px + h * vx + h2 * frac * gx;
        pos[i3 + 1usize] = py + h * vy + h2 * frac * gy;
        pos[i3 + 2usize] = pz + h * vz + h2 * frac * gz;
    }

    let m_i = vert_static[i];
    let k_base = 10.0_f32 * m_i / h2;
    let k_self_base = 25.0_f32 * m_i / h2;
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
    vert_state: &[f32],
    topo_u32: &[u32],
    elem_f32: &mut [f32],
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
    let g0x = -(g1x + g2x + g3x);
    let g0y = -(g1y + g2y + g3y);
    let g0z = -(g1z + g2z + g3z);

    let x0x = vert_state[v0 * 3usize];
    let x0y = vert_state[v0 * 3usize + 1usize];
    let x0z = vert_state[v0 * 3usize + 2usize];
    let x1x = vert_state[v1 * 3usize];
    let x1y = vert_state[v1 * 3usize + 1usize];
    let x1z = vert_state[v1 * 3usize + 2usize];
    let x2x = vert_state[v2 * 3usize];
    let x2y = vert_state[v2 * 3usize + 1usize];
    let x2z = vert_state[v2 * 3usize + 2usize];
    let x3x = vert_state[v3 * 3usize];
    let x3y = vert_state[v3 * 3usize + 1usize];
    let x3z = vert_state[v3 * 3usize + 2usize];

    let f00 = x0x * g0x + x1x * g1x + x2x * g2x + x3x * g3x;
    let f01 = x0x * g0y + x1x * g1y + x2x * g2y + x3x * g3y;
    let f02 = x0x * g0z + x1x * g1z + x2x * g2z + x3x * g3z;
    let f10 = x0y * g0x + x1y * g1x + x2y * g2x + x3y * g3x;
    let f11 = x0y * g0y + x1y * g1y + x2y * g2y + x3y * g3y;
    let f12 = x0y * g0z + x1y * g1z + x2y * g2z + x3y * g3z;
    let f20 = x0z * g0x + x1z * g1x + x2z * g2x + x3z * g3x;
    let f21 = x0z * g0y + x1z * g1y + x2z * g2y + x3z * g3y;
    let f22 = x0z * g0z + x1z * g1z + x2z * g2z + x3z * g3z;

    let cp_base = (off_t_cprev as usize) + tid * 6usize;
    elem_f32[cp_base] = f00 * f00 + f10 * f10 + f20 * f20;
    elem_f32[cp_base + 1usize] = f01 * f01 + f11 * f11 + f21 * f21;
    elem_f32[cp_base + 2usize] = f02 * f02 + f12 * f12 + f22 * f22;
    elem_f32[cp_base + 3usize] = f00 * f01 + f10 * f11 + f20 * f21;
    elem_f32[cp_base + 4usize] = f00 * f02 + f10 * f12 + f20 * f22;
    elem_f32[cp_base + 5usize] = f01 * f02 + f11 * f12 + f21 * f22;
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn vbd_color_step_kernel(
    pos: &mut [f32],
    vert_state: &[f32],
    vert_static: &[f32],
    color_verts: &[u32],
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
    floor_z: f32,
    margin: f32,
    d_hat: f32,
    #[comptime] has_edges: bool,
    #[comptime] has_bends: bool,
    #[comptime] has_tets: bool,
    #[comptime] has_rods: bool,
    #[comptime] has_floor: bool,
    #[comptime] has_self_collision: bool,
) {
    let tid = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(VBD_WORKGROUP) + UNIT_POS;
    if tid >= c_count {
        terminate!();
    }
    let i = color_verts[(c_start + tid) as usize] as usize;
    let nv_u = nv as usize;
    if vert_static[nv_u + i] >= 0.5_f32 {
        terminate!();
    }

    let i3 = i * 3usize;
    let off_pos_prev = 0usize;
    let off_y_targ = 9usize * nv_u;
    let off_floor_k = 12usize * nv_u;
    let off_floor_lam = 13usize * nv_u;
    let off_self_k = 14usize * nv_u;
    let off_col_dual = 15usize * nv_u;

    let px = pos[i3];
    let py = pos[i3 + 1usize];
    let pz = pos[i3 + 2usize];
    let ppx = vert_state[off_pos_prev + i3];
    let ppy = vert_state[off_pos_prev + i3 + 1usize];
    let ppz = vert_state[off_pos_prev + i3 + 2usize];

    let m_i = vert_static[i];
    let h2 = h * h;
    let m_h2 = m_i / h2;
    let damp_h = damping / h;

    let mut f_acc = Array::<f32>::new(3usize);
    f_acc[0usize] = -m_h2 * (px - vert_state[off_y_targ + i3]);
    f_acc[1usize] = -m_h2 * (py - vert_state[off_y_targ + i3 + 1usize]);
    f_acc[2usize] = -m_h2 * (pz - vert_state[off_y_targ + i3 + 2usize]);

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
            let ox = pos[o3];
            let oy = pos[o3 + 1usize];
            let oz = pos[o3 + 2usize];

            let ep_base = eid * 2usize;
            let l0 = elem_f32[ep_base];
            let ks = elem_f32[ep_base + 1usize];

            let dx = px - ox;
            let dy = py - oy;
            let dz = pz - oz;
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
                    let opx = vert_state[off_pos_prev + o3];
                    let opy = vert_state[off_pos_prev + o3 + 1usize];
                    let opz = vert_state[off_pos_prev + o3 + 2usize];
                    let dvx = (px - ppx) - (ox - opx);
                    let dvy = (py - ppy) - (oy - opy);
                    let dvz = (pz - ppz) - (oz - opz);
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

                let x0x = pos[v0 * 3usize];
                let x0y = pos[v0 * 3usize + 1usize];
                let x0z = pos[v0 * 3usize + 2usize];
                let x1x = pos[v1 * 3usize];
                let x1y = pos[v1 * 3usize + 1usize];
                let x1z = pos[v1 * 3usize + 2usize];
                let x2x = pos[v2 * 3usize];
                let x2y = pos[v2 * 3usize + 1usize];
                let x2z = pos[v2 * 3usize + 2usize];
                let x3x = pos[v3 * 3usize];
                let x3y = pos[v3 * 3usize + 1usize];
                let x3z = pos[v3 * 3usize + 2usize];

                let ex = x1x - x0x;
                let ey = x1y - x0y;
                let ez = x1z - x0z;
                let e_len = (ex * ex + ey * ey + ez * ez).sqrt();
                if e_len > 1.0e-9_f32 {
                    let inv_e = 1.0_f32 / e_len;
                    let ehx = ex * inv_e;
                    let ehy = ey * inv_e;
                    let ehz = ez * inv_e;

                    let e02x = x2x - x0x;
                    let e02y = x2y - x0y;
                    let e02z = x2z - x0z;
                    let e03x = x3x - x0x;
                    let e03y = x3y - x0y;
                    let e03z = x3z - x0z;
                    let e12x = x2x - x1x;
                    let e12y = x2y - x1y;
                    let e12z = x2z - x1z;
                    let e13x = x3x - x1x;
                    let e13y = x3y - x1y;
                    let e13z = x3z - x1z;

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
                            let dx0x = x0x - vert_state[off_pos_prev + v0 * 3usize];
                            let dx0y = x0y - vert_state[off_pos_prev + v0 * 3usize + 1usize];
                            let dx0z = x0z - vert_state[off_pos_prev + v0 * 3usize + 2usize];
                            let dx1x = x1x - vert_state[off_pos_prev + v1 * 3usize];
                            let dx1y = x1y - vert_state[off_pos_prev + v1 * 3usize + 1usize];
                            let dx1z = x1z - vert_state[off_pos_prev + v1 * 3usize + 2usize];
                            let dx2x = x2x - vert_state[off_pos_prev + v2 * 3usize];
                            let dx2y = x2y - vert_state[off_pos_prev + v2 * 3usize + 1usize];
                            let dx2z = x2z - vert_state[off_pos_prev + v2 * 3usize + 2usize];
                            let dx3x = x3x - vert_state[off_pos_prev + v3 * 3usize];
                            let dx3y = x3y - vert_state[off_pos_prev + v3 * 3usize + 1usize];
                            let dx3z = x3z - vert_state[off_pos_prev + v3 * 3usize + 2usize];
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

    // 3. SoftTet Stable Neo-Hookean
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

            let x0x = pos[v0 * 3usize];
            let x0y = pos[v0 * 3usize + 1usize];
            let x0z = pos[v0 * 3usize + 2usize];
            let x1x = pos[v1 * 3usize];
            let x1y = pos[v1 * 3usize + 1usize];
            let x1z = pos[v1 * 3usize + 2usize];
            let x2x = pos[v2 * 3usize];
            let x2y = pos[v2 * 3usize + 1usize];
            let x2z = pos[v2 * 3usize + 2usize];
            let x3x = pos[v3 * 3usize];
            let x3y = pos[v3 * 3usize + 1usize];
            let x3z = pos[v3 * 3usize + 2usize];

            let f00 = x0x * g0x + x1x * g1x + x2x * g2x + x3x * g3x;
            let f01 = x0x * g0y + x1x * g1y + x2x * g2y + x3x * g3y;
            let f02 = x0x * g0z + x1x * g1z + x2x * g2z + x3x * g3z;
            let f10 = x0y * g0x + x1y * g1x + x2y * g2x + x3y * g3x;
            let f11 = x0y * g0y + x1y * g1y + x2y * g2y + x3y * g3y;
            let f12 = x0y * g0z + x1y * g1z + x2y * g2z + x3y * g3z;
            let f20 = x0z * g0x + x1z * g1x + x2z * g2x + x3z * g3x;
            let f21 = x0z * g0y + x1z * g1y + x2z * g2y + x3z * g3y;
            let f22 = x0z * g0z + x1z * g1z + x2z * g2z + x3z * g3z;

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
                let de11 =
                    0.5_f32 * ((f01 * f01 + f11 * f11 + f21 * f21) - elem_f32[cp_base + 1usize]);
                let de22 =
                    0.5_f32 * ((f02 * f02 + f12 * f12 + f22 * f22) - elem_f32[cp_base + 2usize]);
                let de01 =
                    0.5_f32 * ((f00 * f01 + f10 * f11 + f20 * f21) - elem_f32[cp_base + 3usize]);
                let de02 =
                    0.5_f32 * ((f00 * f02 + f10 * f12 + f20 * f22) - elem_f32[cp_base + 4usize]);
                let de12 =
                    0.5_f32 * ((f01 * f02 + f11 * f12 + f21 * f22) - elem_f32[cp_base + 5usize]);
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

                let xmx = pos[vm * 3usize];
                let xmy = pos[vm * 3usize + 1usize];
                let xmz = pos[vm * 3usize + 2usize];
                let xix = pos[vi * 3usize];
                let xiy = pos[vi * 3usize + 1usize];
                let xiz = pos[vi * 3usize + 2usize];
                let xpx = pos[vp * 3usize];
                let xpy = pos[vp * 3usize + 1usize];
                let xpz = pos[vp * 3usize + 2usize];

                let e1x = xix - xmx;
                let e1y = xiy - xmy;
                let e1z = xiz - xmz;
                let e2x = xpx - xix;
                let e2y = xpy - xiy;
                let e2z = xpz - xiz;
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
                        let dxmx = xmx - vert_state[off_pos_prev + vm * 3usize];
                        let dxmy = xmy - vert_state[off_pos_prev + vm * 3usize + 1usize];
                        let dxmz = xmz - vert_state[off_pos_prev + vm * 3usize + 2usize];
                        let dxix = xix - vert_state[off_pos_prev + vi * 3usize];
                        let dxiy = xiy - vert_state[off_pos_prev + vi * 3usize + 1usize];
                        let dxiz = xiz - vert_state[off_pos_prev + vi * 3usize + 2usize];
                        let dxpx = xpx - vert_state[off_pos_prev + vp * 3usize];
                        let dxpy = xpy - vert_state[off_pos_prev + vp * 3usize + 1usize];
                        let dxpz = xpz - vert_state[off_pos_prev + vp * 3usize + 2usize];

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
        let phi_floor = pz - floor_z;
        let fk = vert_state[off_floor_k + i];
        let flam = vert_state[off_floor_lam + i];
        let _ = eval_contact_cube(
            px,
            py,
            pz,
            ppx,
            ppy,
            ppz,
            phi_floor,
            0.0_f32,
            0.0_f32,
            1.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            margin,
            fk,
            flam,
            friction,
            h,
            &mut f_acc,
            &mut h_acc,
        );
    }

    let nc_u = nc as usize;
    let mut cid = 0usize;
    while cid < nc_u {
        let (phi, cnx, cny, cnz) = collider_sdf_cube(colliders, cid, px, py, pz);
        let ck_idx = off_col_dual + (2usize * cid) * nv_u + i;
        let kc = vert_state[ck_idx];
        let lam = vert_state[ck_idx + nv_u];
        if lam + kc * (margin - phi) > 0.0_f32 {
            let cb = cid * 20usize;
            let cx = colliders[cb];
            let cy = colliders[cb + 1usize];
            let cz = colliders[cb + 2usize];
            let vx = colliders[cb + 7usize];
            let vy = colliders[cb + 8usize];
            let vz = colliders[cb + 9usize];
            let wx = colliders[cb + 10usize];
            let wy = colliders[cb + 11usize];
            let wz = colliders[cb + 12usize];
            let mu_c = colliders[cb + 17usize];
            let rx = px - cx;
            let ry = py - cy;
            let rz = pz - cz;
            let vsx = vx + (wy * rz - wz * ry);
            let vsy = vy + (wz * rx - wx * rz);
            let vsz = vz + (wx * ry - wy * rx);
            let mu_eff = 0.5_f32 * (friction + mu_c.max(0.0_f32));
            let _ = eval_contact_cube(
                px,
                py,
                pz,
                ppx,
                ppy,
                ppz,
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
                &mut f_acc,
                &mut h_acc,
            );
        }
        cid += 1usize;
    }

    // 6. Spatial-hash self-collision (vertex-vertex & rod segment-segment, strictly SPD 3x3 Hessian)
    if comptime!(has_self_collision) {
        let sc_beg = sc_u32[i] as usize;
        let sc_end = sc_u32[i + 1usize] as usize;
        let eps_u = (1.0e-3_f32 * h).max(1.0e-7_f32);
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
                let rx = px - pos[o3];
                let ry = py - pos[o3 + 1usize];
                let rz = pz - pos[o3 + 2usize];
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
                        let dux = (px - ppx) - (pos[o3] - vert_state[off_pos_prev + o3]);
                        let duy =
                            (py - ppy) - (pos[o3 + 1usize] - vert_state[off_pos_prev + o3 + 1usize]);
                        let duz =
                            (pz - ppz) - (pos[o3 + 2usize] - vert_state[off_pos_prev + o3 + 2usize]);
                        let du_n = dux * nx + duy * ny + duz * nz;
                        let utx = dux - du_n * nx;
                        let uty = duy - du_n * ny;
                        let utz = duz - du_n * nz;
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
                let x0x = pos[v0 * 3usize];
                let x0y = pos[v0 * 3usize + 1usize];
                let x0z = pos[v0 * 3usize + 2usize];
                let x1x = pos[v1 * 3usize];
                let x1y = pos[v1 * 3usize + 1usize];
                let x1z = pos[v1 * 3usize + 2usize];
                let x2x = pos[v2 * 3usize];
                let x2y = pos[v2 * 3usize + 1usize];
                let x2z = pos[v2 * 3usize + 2usize];
                let x3x = pos[v3 * 3usize];
                let x3y = pos[v3 * 3usize + 1usize];
                let x3z = pos[v3 * 3usize + 2usize];
                let (s_p, t_p) = closest_seg_seg_cube(
                    x0x, x0y, x0z, x1x, x1y, x1z, x2x, x2y, x2z, x3x, x3y, x3z,
                );
                let om_s = 1.0_f32 - s_p;
                let om_t = 1.0_f32 - t_p;
                let rx = (om_s * x0x + s_p * x1x) - (om_t * x2x + t_p * x3x);
                let ry = (om_s * x0y + s_p * x1y) - (om_t * x2y + t_p * x3y);
                let rz = (om_s * x0z + s_p * x1z) - (om_t * x2z + t_p * x3z);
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
                            let dx0x = x0x - vert_state[off_pos_prev + v0 * 3usize];
                            let dx0y = x0y - vert_state[off_pos_prev + v0 * 3usize + 1usize];
                            let dx0z = x0z - vert_state[off_pos_prev + v0 * 3usize + 2usize];
                            let dx1x = x1x - vert_state[off_pos_prev + v1 * 3usize];
                            let dx1y = x1y - vert_state[off_pos_prev + v1 * 3usize + 1usize];
                            let dx1z = x1z - vert_state[off_pos_prev + v1 * 3usize + 2usize];
                            let dx2x = x2x - vert_state[off_pos_prev + v2 * 3usize];
                            let dx2y = x2y - vert_state[off_pos_prev + v2 * 3usize + 1usize];
                            let dx2z = x2z - vert_state[off_pos_prev + v2 * 3usize + 2usize];
                            let dx3x = x3x - vert_state[off_pos_prev + v3 * 3usize];
                            let dx3y = x3y - vert_state[off_pos_prev + v3 * 3usize + 1usize];
                            let dx3z = x3z - vert_state[off_pos_prev + v3 * 3usize + 2usize];
                            let dux = om_s * dx0x + s_p * dx1x - om_t * dx2x - t_p * dx3x;
                            let duy = om_s * dx0y + s_p * dx1y - om_t * dx2y - t_p * dx3y;
                            let duz = om_s * dx0z + s_p * dx1z - om_t * dx2z - t_p * dx3z;
                            let du_n = dux * nx + duy * ny + duz * nz;
                            let utx = dux - du_n * nx;
                            let uty = duy - du_n * ny;
                            let utz = duz - du_n * nz;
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
        if dx * dx + dy * dy + dz * dz > 1.0e-12_f32 {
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

                let x0x = pos[v0 * 3usize];
                let x0y = pos[v0 * 3usize + 1usize];
                let x0z = pos[v0 * 3usize + 2usize];
                let x1x = pos[v1 * 3usize];
                let x1y = pos[v1 * 3usize + 1usize];
                let x1z = pos[v1 * 3usize + 2usize];
                let x2x = pos[v2 * 3usize];
                let x2y = pos[v2 * 3usize + 1usize];
                let x2z = pos[v2 * 3usize + 2usize];
                let x3x = pos[v3 * 3usize];
                let x3y = pos[v3 * 3usize + 1usize];
                let x3z = pos[v3 * 3usize + 2usize];

                let f00 = x0x * g0x + x1x * g1x + x2x * g2x + x3x * g3x;
                let f01 = x0x * g0y + x1x * g1y + x2x * g2y + x3x * g3y;
                let f02 = x0x * g0z + x1x * g1z + x2x * g2z + x3x * g3z;
                let f10 = x0y * g0x + x1y * g1x + x2y * g2x + x3y * g3x;
                let f11 = x0y * g0y + x1y * g1y + x2y * g2y + x3y * g3y;
                let f12 = x0y * g0z + x1y * g1z + x2y * g2z + x3y * g3z;
                let f20 = x0z * g0x + x1z * g1x + x2z * g2x + x3z * g3x;
                let f21 = x0z * g0y + x1z * g1y + x2z * g2y + x3z * g3y;
                let f22 = x0z * g0z + x1z * g1z + x2z * g2z + x3z * g3z;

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
                if j_cur > 0.05_f32 {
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
                    let slope = wx * dx + wy * dy + wz * dz;
                    if slope < -1.0e-12_f32 {
                        alpha = alpha.min(0.9_f32 * (j_cur - 0.02_f32) / (-slope));
                    }
                }
                idx += 1usize;
            }
        }
    }

    let a_clamped = alpha.clamp(0.0_f32, 1.0_f32);
    pos[i3] = px + a_clamped * dx;
    pos[i3 + 1usize] = py + a_clamped * dy;
    pos[i3 + 2usize] = pz + a_clamped * dz;
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn vbd_post_substep_kernel(
    pos: &[f32],
    vert_state: &mut [f32],
    vert_static: &[f32],
    colliders: &[f32],
    sc_u32: &[u32],
    wrench_u32: &[Atomic<u32>],
    metrics_u32: &[Atomic<u32>],
    nv: u32,
    nc: u32,
    off_sc_list: u32,
    off_sc_pairs: u32,
    h: f32,
    friction: f32,
    floor_z: f32,
    margin: f32,
    d_hat: f32,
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
        let off_pos_prev = 0usize;
        let off_vel = 3usize * nv_u;
        let off_accel = 6usize * nv_u;
        let off_floor_k = 12usize * nv_u;
        let off_floor_lam = 13usize * nv_u;
        let off_self_k = 14usize * nv_u;
        let off_col_dual = 15usize * nv_u;

        let px = pos[i3];
        let py = pos[i3 + 1usize];
        let pz = pos[i3 + 2usize];
        let ppx = vert_state[off_pos_prev + i3];
        let ppy = vert_state[off_pos_prev + i3 + 1usize];
        let ppz = vert_state[off_pos_prev + i3 + 2usize];

        let inv_h = 1.0_f32 / h;
        let vnx = (px - ppx) * inv_h;
        let vny = (py - ppy) * inv_h;
        let vnz = (pz - ppz) * inv_h;

        let vox = vert_state[off_vel + i3];
        let voy = vert_state[off_vel + i3 + 1usize];
        let voz = vert_state[off_vel + i3 + 2usize];
        vert_state[off_accel + i3] = (vnx - vox) * inv_h;
        vert_state[off_accel + i3 + 1usize] = (vny - voy) * inv_h;
        vert_state[off_accel + i3 + 2usize] = (vnz - voz) * inv_h;
        vert_state[off_vel + i3] = vnx;
        vert_state[off_vel + i3 + 1usize] = vny;
        vert_state[off_vel + i3 + 2usize] = vnz;

        let pinned = vert_static[nv_u + i];
        let nc_u = nc as usize;
        if pinned < 0.5_f32 {
            let m_i = vert_static[i];
            let h2 = h * h;
            let k_base = 10.0_f32 * m_i / h2;
            let k_max = 1.0e3_f32 * m_i / h2;
            let lam_max = k_max * margin.max(0.01_f32);
            let pen_thresh = 0.25_f32 * margin.max(1.0e-3_f32);
            let beta_al = 0.5_f32;

            if comptime!(has_floor) {
                let fk = vert_state[off_floor_k + i];
                let flam = vert_state[off_floor_lam + i];
                let dp_f = margin - (pz - floor_z);
                if flam + fk * dp_f > 0.0_f32 {
                    vert_state[off_floor_lam + i] =
                        (flam + beta_al * fk * dp_f).clamp(0.0_f32, lam_max);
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
                    let (phi, cnx, cny, cnz) = collider_sdf_cube(colliders, cid, px, py, pz);
                    let cb = cid * 20usize;
                    let cx = colliders[cb];
                    let cy = colliders[cb + 1usize];
                    let cz = colliders[cb + 2usize];
                    let vx = colliders[cb + 7usize];
                    let vy = colliders[cb + 8usize];
                    let vz = colliders[cb + 9usize];
                    let wx = colliders[cb + 10usize];
                    let wy = colliders[cb + 11usize];
                    let wz = colliders[cb + 12usize];
                    let mu_c = colliders[cb + 17usize];
                    let rx = px - cx;
                    let ry = py - cy;
                    let rz = pz - cz;
                    let vsx = vx + (wy * rz - wz * ry);
                    let vsy = vy + (wz * rx - wx * rz);
                    let vsz = vz + (wx * ry - wy * rx);
                    let mu_eff = 0.5_f32 * (friction + mu_c.max(0.0_f32));
                    let (fn_mag, dp, fcx, fcy, fcz) = eval_contact_cube(
                        px,
                        py,
                        pz,
                        ppx,
                        ppy,
                        ppz,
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
                        let wb = cid * 6usize;
                        atomic_add_f32_cas(wrench_u32, wb, fbx);
                        atomic_add_f32_cas(wrench_u32, wb + 1usize, fby);
                        atomic_add_f32_cas(wrench_u32, wb + 2usize, fbz);
                        atomic_add_f32_cas(wrench_u32, wb + 3usize, tbx);
                        atomic_add_f32_cas(wrench_u32, wb + 4usize, tby);
                        atomic_add_f32_cas(wrench_u32, wb + 5usize, tbz);

                        vert_state[ck_idx + nv_u] =
                            (lam + beta_al * kc * dp).clamp(0.0_f32, lam_max);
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
                        let o3 = other * 3usize;
                        let dx = px - pos[o3];
                        let dy = py - pos[o3 + 1usize];
                        let dz = pz - pos[o3 + 2usize];
                        let dp = d_hat - (dx * dx + dy * dy + dz * dz).sqrt();
                        max_sp = max_sp.max(dp);
                    } else {
                        let x0x = pos[v0 * 3usize];
                        let x0y = pos[v0 * 3usize + 1usize];
                        let x0z = pos[v0 * 3usize + 2usize];
                        let x1x = pos[v1 * 3usize];
                        let x1y = pos[v1 * 3usize + 1usize];
                        let x1z = pos[v1 * 3usize + 2usize];
                        let x2x = pos[v2 * 3usize];
                        let x2y = pos[v2 * 3usize + 1usize];
                        let x2z = pos[v2 * 3usize + 2usize];
                        let x3x = pos[v3 * 3usize];
                        let x3y = pos[v3 * 3usize + 1usize];
                        let x3z = pos[v3 * 3usize + 2usize];
                        let (s_p, t_p) = closest_seg_seg_cube(
                            x0x, x0y, x0z, x1x, x1y, x1z, x2x, x2y, x2z, x3x, x3y, x3z,
                        );
                        let om_s = 1.0_f32 - s_p;
                        let om_t = 1.0_f32 - t_p;
                        let dx = (om_s * x0x + s_p * x1x) - (om_t * x2x + t_p * x3x);
                        let dy = (om_s * x0y + s_p * x1y) - (om_t * x2y + t_p * x3y);
                        let dz = (om_s * x0z + s_p * x1z) - (om_t * x2z + t_p * x3z);
                        let dp = d_hat - (dx * dx + dy * dy + dz * dz).sqrt();
                        max_sp = max_sp.max(dp);
                    }
                    sc_idx += 1usize;
                }
                let k_self_base = 25.0_f32 * m_i / h2;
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
            mx_v = m * px;
            my_v = m * py;
            mz_v = m * pz;
            let off_r = 2usize * nv_u;
            let dxr = px - vert_static[off_r + i3];
            let dyr = py - vert_static[off_r + i3 + 1usize];
            let dzr = pz - vert_static[off_r + i3 + 2usize];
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
            atomic_add_f32_cas(metrics_u32, 0usize, s_ke[0usize]);
            atomic_add_f32_cas(metrics_u32, 1usize, s_mx[0usize]);
            atomic_add_f32_cas(metrics_u32, 2usize, s_my[0usize]);
            atomic_add_f32_cas(metrics_u32, 3usize, s_mz[0usize]);
            atomic_add_f32_cas(metrics_u32, 4usize, s_m[0usize]);
            atomic_max_f32_cas(metrics_u32, 5usize, s_d[0usize]);
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn vbd_elem_metrics_kernel(
    pos: &[f32],
    topo_u32: &[u32],
    elem_f32: &[f32],
    metrics_u32: &[Atomic<u32>],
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
        let dx = pos[a * 3usize] - pos[b * 3usize];
        let dy = pos[a * 3usize + 1usize] - pos[b * 3usize + 1usize];
        let dz = pos[a * 3usize + 2usize] - pos[b * 3usize + 2usize];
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
            let x0x = pos[v0 * 3usize];
            let x0y = pos[v0 * 3usize + 1usize];
            let x0z = pos[v0 * 3usize + 2usize];
            let x1x = pos[v1 * 3usize];
            let x1y = pos[v1 * 3usize + 1usize];
            let x1z = pos[v1 * 3usize + 2usize];
            let x2x = pos[v2 * 3usize];
            let x2y = pos[v2 * 3usize + 1usize];
            let x2z = pos[v2 * 3usize + 2usize];
            let x3x = pos[v3 * 3usize];
            let x3y = pos[v3 * 3usize + 1usize];
            let x3z = pos[v3 * 3usize + 2usize];
            let ex = x1x - x0x;
            let ey = x1y - x0y;
            let ez = x1z - x0z;
            let e_len = (ex * ex + ey * ey + ez * ez).sqrt();
            if e_len > 1.0e-9_f32 {
                let ehx = ex / e_len;
                let ehy = ey / e_len;
                let ehz = ez / e_len;
                let e02x = x2x - x0x;
                let e02y = x2y - x0y;
                let e02z = x2z - x0z;
                let e03x = x3x - x0x;
                let e03y = x3y - x0y;
                let e03z = x3z - x0z;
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
        let g0x = -(g1x + g2x + g3x);
        let g0y = -(g1y + g2y + g3y);
        let g0z = -(g1z + g2z + g3z);
        let x0x = pos[v0 * 3usize];
        let x0y = pos[v0 * 3usize + 1usize];
        let x0z = pos[v0 * 3usize + 2usize];
        let x1x = pos[v1 * 3usize];
        let x1y = pos[v1 * 3usize + 1usize];
        let x1z = pos[v1 * 3usize + 2usize];
        let x2x = pos[v2 * 3usize];
        let x2y = pos[v2 * 3usize + 1usize];
        let x2z = pos[v2 * 3usize + 2usize];
        let x3x = pos[v3 * 3usize];
        let x3y = pos[v3 * 3usize + 1usize];
        let x3z = pos[v3 * 3usize + 2usize];

        let f00 = x0x * g0x + x1x * g1x + x2x * g2x + x3x * g3x;
        let f01 = x0x * g0y + x1x * g1y + x2x * g2y + x3x * g3y;
        let f02 = x0x * g0z + x1x * g1z + x2x * g2z + x3x * g3z;
        let f10 = x0y * g0x + x1y * g1x + x2y * g2x + x3y * g3x;
        let f11 = x0y * g0y + x1y * g1y + x2y * g2y + x3y * g3y;
        let f12 = x0y * g0z + x1y * g1z + x2y * g2z + x3y * g3z;
        let f20 = x0z * g0x + x1z * g1x + x2z * g2x + x3z * g3x;
        let f21 = x0z * g0y + x1z * g1y + x2z * g2y + x3z * g3y;
        let f22 = x0z * g0z + x1z * g1z + x2z * g2z + x3z * g3z;
        let c00 = f11 * f22 - f21 * f12;
        let c10 = f21 * f02 - f01 * f22;
        let c20 = f01 * f12 - f11 * f02;
        let j_det = f00 * c00 + f10 * c10 + f20 * c20;
        let ic = f00 * f00 + f01 * f01 + f02 * f02 + f10 * f10 + f11 * f11 + f12 * f12 + f20 * f20
            + f21 * f21
            + f22 * f22;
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
            let e1x = pos[vi * 3usize] - pos[vm * 3usize];
            let e1y = pos[vi * 3usize + 1usize] - pos[vm * 3usize + 1usize];
            let e1z = pos[vi * 3usize + 2usize] - pos[vm * 3usize + 2usize];
            let e2x = pos[vp * 3usize] - pos[vi * 3usize];
            let e2y = pos[vp * 3usize + 1usize] - pos[vi * 3usize + 1usize];
            let e2z = pos[vp * 3usize + 2usize] - pos[vi * 3usize + 2usize];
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
        atomic_add_f32_cas(metrics_u32, 6usize, s_pe[0usize]);
        atomic_min_f32_cas(metrics_u32, 7usize, s_mj[0usize]);
    }
}

// ------------------------------------------------------------------ GPU solver host wrapper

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
    if n > 0.0 {
        [r[0] / n, r[1] / n, r[2] / n, r[3] / n]
    } else {
        r
    }
}

pub struct GpuVbdSolver {
    pub problem: VbdProblem,
    pub device: DeviceInfo,
    client: Client,
    pos_h: Handle,
    vert_state_h: Handle,
    vert_static_h: Handle,
    color_verts_h: Handle,
    topo_u32_h: Handle,
    elem_f32_h: Handle,
    colliders_h: Handle,
    sc_u32_h: Handle,
    wrench_h: Handle,
    metrics_h: Handle,
    topo_len: usize,
    elem_len: usize,
    colliders_cap: usize,
    col_state_cap: usize,
    sc_u32_cap: usize,
    wrench_cap: usize,
    col_ids: Vec<i32>,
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

        let mut pos_host = Vec::with_capacity(3 * nv);
        for p in &problem.rest_pos {
            pos_host.push(p[0] as f32);
            pos_host.push(p[1] as f32);
            pos_host.push(p[2] as f32);
        }

        let col_state_cap = 4usize;
        let mut vert_state_host = vec![0.0_f32; (15 + 2 * col_state_cap) * nv];
        vert_state_host[..3 * nv].copy_from_slice(&pos_host);

        let mut vert_static_host = Vec::with_capacity(5 * nv);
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
        let vert_state_h = HostStaging::upload_slice(&client, &vert_state_host);
        let vert_static_h = HostStaging::upload_slice(&client, &vert_static_host);
        let color_verts_h = HostStaging::upload_slice(&client, &problem.coloring.color_verts);
        let topo_u32_h = HostStaging::upload_slice(&client, &topo);
        let elem_f32_h = HostStaging::upload_slice(&client, &elem_f32);
        let colliders_cap = 4usize;
        let wrench_cap = 4usize;
        let sc_u32_cap = (nv + 1 + 16).max(32);
        let colliders_h = HostStaging::upload_slice(&client, &vec![0.0_f32; 20 * colliders_cap]);
        let sc_u32_h = HostStaging::upload_slice(&client, &vec![0u32; sc_u32_cap]);
        let wrench_h = HostStaging::upload_slice(&client, &vec![0u32; 6 * wrench_cap]);
        let metrics_h = HostStaging::upload_slice(&client, &[0u32; 8]);

        let mut total_m = 0.0;
        let mut com = [0.0; 3];
        for i in 0..nv {
            let m = problem.masses[i];
            total_m += m;
            com = vadd(com, vscale(problem.rest_pos[i], m));
        }
        if total_m > 0.0 {
            com = vscale(com, 1.0 / total_m);
        }
        let last_stats = VbdStepStats {
            vertex_count: nv,
            kinetic_energy: 0.0,
            elastic_energy: 0.0,
            com,
            max_disp: 0.0,
            min_det_f: 1.0,
        };

        Ok(Self {
            problem,
            device: dev,
            client,
            pos_h,
            vert_state_h,
            vert_static_h,
            color_verts_h,
            topo_u32_h,
            elem_f32_h,
            colliders_h,
            sc_u32_h,
            wrench_h,
            metrics_h,
            topo_len: topo.len(),
            elem_len: elem_f32.len(),
            colliders_cap,
            col_state_cap,
            sc_u32_cap,
            wrench_cap,
            col_ids: Vec::new(),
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

    pub fn read_positions(&self) -> Result<Vec<[f64; 3]>, String> {
        HostStaging::sync(&self.client)?;
        let raw: Vec<f32> = HostStaging::read_typed(&self.client, self.pos_h.clone())?;
        Ok(raw
            .chunks_exact(3)
            .map(|c| [c[0] as f64, c[1] as f64, c[2] as f64])
            .collect())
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
        let iterations = iterations_override
            .unwrap_or(self.problem.config.iterations)
            .max(1);
        let h = (dt / (substeps as f64)) as f32;

        if nc > self.colliders_cap {
            self.colliders_cap = nc.next_power_of_two();
            self.colliders_h =
                HostStaging::upload_slice(&self.client, &vec![0.0_f32; 20 * self.colliders_cap]);
        }
        if nc > self.wrench_cap {
            self.wrench_cap = nc.next_power_of_two();
            self.wrench_h =
                HostStaging::upload_slice(&self.client, &vec![0u32; 6 * self.wrench_cap]);
        }
        let col_ids_same = self.col_ids.len() == nc
            && self
                .col_ids
                .iter()
                .zip(colliders.iter())
                .all(|(&old_id, c)| old_id == c.id);
        if !col_ids_same || nc > self.col_state_cap {
            HostStaging::sync(&self.client)?;
            let old_state: Vec<f32> =
                HostStaging::read_typed(&self.client, self.vert_state_h.clone())?;
            let new_cap = self.col_state_cap.max(nc.next_power_of_two().max(4));
            let mut new_state = vec![0.0_f32; (15 + 2 * new_cap) * nv];
            new_state[..15 * nv].copy_from_slice(&old_state[..15 * nv]);
            for (new_cid, col) in colliders.iter().enumerate() {
                let dst_k = (15 + 2 * new_cid) * nv;
                let dst_l = dst_k + nv;
                if let Some(old_cid) = self.col_ids.iter().position(|&id| id == col.id) {
                    let src_k = (15 + 2 * old_cid) * nv;
                    let src_l = src_k + nv;
                    new_state[dst_k..dst_k + nv].copy_from_slice(&old_state[src_k..src_k + nv]);
                    new_state[dst_l..dst_l + nv].copy_from_slice(&old_state[src_l..src_l + nv]);
                }
            }
            self.col_state_cap = new_cap;
            self.col_ids = colliders.iter().map(|c| c.id).collect();
            self.vert_state_h = HostStaging::upload_slice(&self.client, &new_state);
        }
        let vert_state_len = (15 + 2 * self.col_state_cap) * nv;
        if nc > 0 {
            let zeros = vec![0u32; 6 * nc];
            HostStaging::write_bytes(&self.client, &self.wrench_h, u32::as_bytes(&zeros));
        }

        let has_edges = ne > 0;
        let has_bends = nb > 0;
        let has_tets = nt > 0;
        let has_rods = nr > 0;
        let has_floor = self.problem.config.floor_z.is_finite();
        let has_self_collision = self.problem.config.self_collision;
        let floor_z = if has_floor {
            self.problem.config.floor_z as f32
        } else {
            -1.0e20_f32
        };

        let mu = self.problem.mu as f32;
        let lam_nh = self.problem.lam_nh as f32;
        let damping = self.problem.config.damping as f32;
        let friction = self.problem.config.friction as f32;
        let margin = self.problem.contact_margin as f32;
        let d_hat = self.problem.config.contact_thickness.max(1e-4) as f32;

        let (nv_count, nv_dim) = linear_dispatch_64(nv as u32);
        let (nt_count, nt_dim) = linear_dispatch_64((nt.max(1)) as u32);
        let mut col_buf = vec![0.0_f32; 20 * nc.max(1)];
        let mut off_sc_list = (nv + 1) as u32;
        let mut off_sc_pairs = (nv + 2) as u32;

        for sub in 0..substeps {
            let t_sub = ((sub + 1) as f64) * (h as f64);
            if nc > 0 {
                for (cid, col) in colliders.iter().enumerate() {
                    let p_sub = vadd(col.pos, vscale(col.vel, t_sub));
                    let q_sub = quat_advance_f64(col.quat, col.angvel, t_sub);
                    let b = cid * 20;
                    col_buf[b] = p_sub[0] as f32;
                    col_buf[b + 1] = p_sub[1] as f32;
                    col_buf[b + 2] = p_sub[2] as f32;
                    col_buf[b + 3] = q_sub[0] as f32;
                    col_buf[b + 4] = q_sub[1] as f32;
                    col_buf[b + 5] = q_sub[2] as f32;
                    col_buf[b + 6] = q_sub[3] as f32;
                    col_buf[b + 7] = col.vel[0] as f32;
                    col_buf[b + 8] = col.vel[1] as f32;
                    col_buf[b + 9] = col.vel[2] as f32;
                    col_buf[b + 10] = col.angvel[0] as f32;
                    col_buf[b + 11] = col.angvel[1] as f32;
                    col_buf[b + 12] = col.angvel[2] as f32;
                    col_buf[b + 13] = (col.kind as u32) as f32;
                    col_buf[b + 14] = col.dims[0] as f32;
                    col_buf[b + 15] = col.dims[1] as f32;
                    col_buf[b + 16] = col.dims[2] as f32;
                    col_buf[b + 17] = col.friction as f32;
                }
                HostStaging::write_bytes(&self.client, &self.colliders_h, f32::as_bytes(&col_buf));
            }

            unsafe {
                vbd_init_substep_kernel::launch_unchecked(
                    &self.client,
                    nv_count.clone(),
                    nv_dim,
                    BufferArg::from_raw_parts(self.pos_h.clone(), 3 * nv),
                    BufferArg::from_raw_parts(self.vert_state_h.clone(), vert_state_len),
                    BufferArg::from_raw_parts(self.vert_static_h.clone(), 5 * nv),
                    nv as u32,
                    nc as u32,
                    h,
                    gravity[0] as f32,
                    gravity[1] as f32,
                    gravity[2] as f32,
                );
            }

            if has_self_collision {
                let pos_cur = self.read_positions()?;
                let sc_list = build_self_contacts(&self.problem, &pos_cur);
                let (sc_buf, o_list, o_pairs) = sc_list.pack_gpu_u32();
                off_sc_list = o_list;
                off_sc_pairs = o_pairs;
                if sc_buf.len() > self.sc_u32_cap {
                    self.sc_u32_cap = sc_buf.len().next_power_of_two();
                    let mut padded = vec![0u32; self.sc_u32_cap];
                    padded[..sc_buf.len()].copy_from_slice(&sc_buf);
                    self.sc_u32_h = HostStaging::upload_slice(&self.client, &padded);
                } else {
                    HostStaging::write_bytes(&self.client, &self.sc_u32_h, u32::as_bytes(&sc_buf));
                }
            }

            if has_tets {
                unsafe {
                    vbd_prep_tets_kernel::launch_unchecked(
                        &self.client,
                        nt_count.clone(),
                        nt_dim,
                        BufferArg::from_raw_parts(self.vert_state_h.clone(), vert_state_len),
                        BufferArg::from_raw_parts(self.topo_u32_h.clone(), self.topo_len),
                        BufferArg::from_raw_parts(self.elem_f32_h.clone(), self.elem_len),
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
                            BufferArg::from_raw_parts(self.pos_h.clone(), 3 * nv),
                            BufferArg::from_raw_parts(self.vert_state_h.clone(), vert_state_len),
                            BufferArg::from_raw_parts(self.vert_static_h.clone(), 5 * nv),
                            BufferArg::from_raw_parts(self.color_verts_h.clone(), nv),
                            BufferArg::from_raw_parts(self.topo_u32_h.clone(), self.topo_len),
                            BufferArg::from_raw_parts(self.elem_f32_h.clone(), self.elem_len),
                            BufferArg::from_raw_parts(
                                self.colliders_h.clone(),
                                20 * self.colliders_cap,
                            ),
                            BufferArg::from_raw_parts(self.sc_u32_h.clone(), self.sc_u32_cap),
                            c0,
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
                            floor_z,
                            margin,
                            d_hat,
                            has_edges,
                            has_bends,
                            has_tets,
                            has_rods,
                            has_floor,
                            has_self_collision,
                        );
                    }
                }
            }

            let is_last = sub + 1 == substeps;
            if is_last {
                let init_m = [
                    0u32,
                    0u32,
                    0u32,
                    0u32,
                    0u32,
                    0u32,
                    0u32,
                    if nt > 0 { 1.0e30_f32 } else { 1.0_f32 }.to_bits(),
                ];
                HostStaging::write_bytes(&self.client, &self.metrics_h, u32::as_bytes(&init_m));
            }

            unsafe {
                vbd_post_substep_kernel::launch_unchecked(
                    &self.client,
                    nv_count.clone(),
                    nv_dim,
                    BufferArg::from_raw_parts(self.pos_h.clone(), 3 * nv),
                    BufferArg::from_raw_parts(self.vert_state_h.clone(), vert_state_len),
                    BufferArg::from_raw_parts(self.vert_static_h.clone(), 5 * nv),
                    BufferArg::from_raw_parts(
                        self.colliders_h.clone(),
                        20 * self.colliders_cap,
                    ),
                    BufferArg::from_raw_parts(self.sc_u32_h.clone(), self.sc_u32_cap),
                    BufferArg::from_raw_parts(self.wrench_h.clone(), 6 * self.wrench_cap),
                    BufferArg::from_raw_parts(self.metrics_h.clone(), 8),
                    nv as u32,
                    nc as u32,
                    off_sc_list,
                    off_sc_pairs,
                    h,
                    friction,
                    floor_z,
                    margin,
                    d_hat,
                    has_floor,
                    has_self_collision,
                    is_last,
                );
            }
        }

        let max_elem = ne.max(nb).max(nt).max(nr).max(1) as u32;
        let (em_count, em_dim) = linear_dispatch_64(max_elem);
        unsafe {
            vbd_elem_metrics_kernel::launch_unchecked(
                &self.client,
                em_count,
                em_dim,
                BufferArg::from_raw_parts(self.pos_h.clone(), 3 * nv),
                BufferArg::from_raw_parts(self.topo_u32_h.clone(), self.topo_len),
                BufferArg::from_raw_parts(self.elem_f32_h.clone(), self.elem_len),
                BufferArg::from_raw_parts(self.metrics_h.clone(), 8),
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

        HostStaging::sync(&self.client)?;
        let m_bits: Vec<u32> = HostStaging::read_typed(&self.client, self.metrics_h.clone())?;
        let ke = f32::from_bits(m_bits[0]) as f64;
        let mx = f32::from_bits(m_bits[1]) as f64;
        let my = f32::from_bits(m_bits[2]) as f64;
        let mz = f32::from_bits(m_bits[3]) as f64;
        let tm = f32::from_bits(m_bits[4]) as f64;
        let max_disp = f32::from_bits(m_bits[5]) as f64;
        let pe = f32::from_bits(m_bits[6]) as f64;
        let min_det_f = f32::from_bits(m_bits[7]) as f64;
        let com = if tm > 0.0 {
            [mx / tm, my / tm, mz / tm]
        } else {
            [0.0; 3]
        };

        self.last_stats = VbdStepStats {
            vertex_count: nv,
            kinetic_energy: ke,
            elastic_energy: pe,
            com,
            max_disp,
            min_det_f,
        };

        let mut wrenches = vec![[0.0; 6]; nc];
        if nc > 0 {
            let w_bits: Vec<u32> = HostStaging::read_typed(&self.client, self.wrench_h.clone())?;
            let inv_sub = 1.0 / (substeps as f64);
            for cid in 0..nc {
                let wb = cid * 6;
                for k in 0..6 {
                    wrenches[cid][k] = (f32::from_bits(w_bits[wb + k]) as f64) * inv_sub;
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
    println!(
        "omp-vbd v{} --selftest: runtimes=[{}], devices={}",
        crate::VERSION,
        runtimes.join(","),
        devices.len()
    );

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
        cpu_cloth_st = cpu_cloth
            .step(0.01, [0.0, 0.0, -9.81], &[], None, None)?
            .0;
    }
    let cpu_sag = 1.0
        - cpu_cloth
            .pos
            .iter()
            .map(|p| p[2])
            .fold(f64::INFINITY, f64::min);
    assert!(cpu_sag > 0.01 && cpu_sag < 0.6);
    println!(
        "  [PASS] CPU cloth drape: sag={cpu_sag:.4} m, KE={:.3e} J, PE={:.4} J",
        cpu_cloth_st.kinetic_energy, cpu_cloth_st.elastic_energy
    );

    let mut cpu_cube = CpuVbdSolver::new(VbdProblem::from_config(&cube_cfg)?);
    let mut cpu_min_det = f64::INFINITY;
    for _ in 0..60 {
        let st = cpu_cube
            .step(0.01, [0.0, 0.0, -9.81], &[], None, None)?
            .0;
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
            g_st = gpu_cloth
                .step(0.01, [0.0, 0.0, -9.81], &[], None, None)?
                .0;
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
            g_cube_st = gpu_cube
                .step(0.01, [0.0, 0.0, -9.81], &[], None, None)?
                .0;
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
