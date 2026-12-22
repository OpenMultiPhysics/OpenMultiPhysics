//! CubeCL `0.11.4` GPU runtime discovery, client setup, capability probing, and host staging.
//!
//! Re-exported from the shared `omp-cubecl-rt` crate so `omp-gpu` shares a single
//! `INITIALIZED_WGPU` registration table and cache guard across `lbm`, `mpm`, and `vbd`.

pub use omp_cubecl_rt::{
    BackendKind, DeviceCapabilities, DeviceInfo, HostStaging, RuntimeKind, available_runtimes, cuda_available,
    device_rank_key, enumerate_devices, init_client, init_cubecl_cache, parse_sysfs_hex_u32, parse_sysfs_u64,
    refine_capabilities, resolve_cubecl_cache_dir_from, select_device, select_dx12_vram_bytes,
    select_vulkan_vram_bytes, vram_fallback_from_limit_mb,
};
