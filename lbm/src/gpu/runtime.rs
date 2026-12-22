//! Runtime availability probing (`wgpu` + dynamic CUDA detection) and cache setup.
//!
//! Re-exported from `omp_cubecl_rt::runtime`.

pub use omp_cubecl_rt::runtime::{available_runtimes, cuda_available, init_cubecl_cache, resolve_cubecl_cache_dir_from};
