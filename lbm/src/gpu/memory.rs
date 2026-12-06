//! CubeCL client initialization with once-per-device `ExclusivePages` registration.

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, OnceLock};

use cubecl::Device;
use cubecl::features::{AtomicUsage, TypeUsage};
use cubecl::prelude::*;
use cubecl::wgpu::{
    AutoGraphicsApi, MemoryConfiguration, RuntimeOptions, WgpuDevice, WgpuInitError,
    try_init_setup,
};
use half::f16;

use super::devices::DeviceInfo;
use super::{DeviceCapabilities, RuntimeKind};

static INITIALIZED_WGPU: OnceLock<Mutex<HashSet<WgpuDevice>>> = OnceLock::new();

/// Initializes (or retrieves) the CubeCL `Client` for `dev`.
///
/// For `wgpu` devices, registers `MemoryConfiguration::ExclusivePages` at most once per
/// `WgpuDevice` so repeated calls never panic with `"Service already initialized."`.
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
            Ok(Ok(_setup)) => {
                guard.insert(wgpu_dev.clone());
            }
            Ok(Err(WgpuInitError::Registration { .. })) => {
                // Already registered in CubeCL's service map; safe to reuse existing client.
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

    let client = catch_unwind(AssertUnwindSafe(|| Device::Wgpu(wgpu_dev).client())).map_err(|_| {
        format!(
            "wgpu client creation panicked for device {} ({})",
            dev.id, dev.name
        )
    })?;
    Ok(client)
}

#[cfg(not(target_os = "macos"))]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    if !super::runtime::cuda_available() {
        return Err(format!(
            "CUDA driver is unavailable for device {} ({})",
            dev.id, dev.name
        ));
    }
    let idx = dev.runtime_index;
    catch_unwind(AssertUnwindSafe(|| {
        Device::Cuda(cubecl::device::CudaDevice::new(idx)).client()
    }))
    .map_err(|_| {
        format!(
            "CUDA client initialization failed for device {} ({})",
            dev.id, dev.name
        )
    })
}

#[cfg(target_os = "macos")]
fn init_cuda_client(dev: &DeviceInfo) -> Result<Client, String> {
    Err(format!(
        "CUDA runtime is not compiled on macOS (device {} {})",
        dev.id, dev.name
    ))
}

/// Refines enumerated adapter capabilities using initialized CubeCL `Client::properties()`.
pub fn refine_capabilities(base: &DeviceCapabilities, client: &Client) -> DeviceCapabilities {
    let props = client.properties();
    let f16_usage = props.features.type_usage(f16::elem_type_native().into());
    let f16_supported = base.shader_f16
        && f16_usage.contains(TypeUsage::Buffer)
        && f16_usage.contains(TypeUsage::Arithmetic);

    let f32_atomic_supported = base.shader_float32_atomic
        && props
            .features
            .atomic_type_usage(Type::atomic(f32::elem_type_native().with_vector_size(1)))
            .contains(AtomicUsage::Add);

    DeviceCapabilities {
        shader_f16: f16_supported,
        shader_float32_atomic: f32_atomic_supported,
        max_storage_buffer_binding_size: base.max_storage_buffer_binding_size,
        max_buffer_size: base.max_buffer_size,
        max_workgroups_per_dim: base.max_workgroups_per_dim,
    }
}
