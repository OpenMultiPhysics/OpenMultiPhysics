//! GPU runtime abstraction, device discovery, client initialization, and host staging.
//!
//! Re-exported from the shared `omp-cubecl-rt` crate so `omp-gpu` shares a single
//! `INITIALIZED_WGPU` registration table and cache guard across `lbm`, `mpm`, and `vbd`.

pub mod devices;
pub mod memory;
pub mod runtime;
pub mod staging;

pub use omp_cubecl_rt::{BackendKind, DeviceCapabilities, Fp16sPath, RuntimeKind};
