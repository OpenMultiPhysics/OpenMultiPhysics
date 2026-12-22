//! Cross-runtime device enumeration without allocating lattice buffers.
//!
//! Re-exported from `omp_cubecl_rt::devices`.

pub use omp_cubecl_rt::devices::{
    DeviceInfo, device_rank_key, enumerate_devices, parse_sysfs_hex_u32, parse_sysfs_u64, select_best_device_index,
    select_best_device_index_with_warning, select_dx12_vram_bytes, select_vulkan_vram_bytes,
    vram_fallback_from_limit_mb,
};
