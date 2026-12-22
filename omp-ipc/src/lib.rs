//! Lightweight inter-process communication helpers for OpenMultiPhysics GPU solver helpers
//! (`omp-gpu`, `omp-lbm`, `omp-mpm`, `omp-vbd`).
//!
//! Intentionally depends on zero GPU crates (`cubecl`, `wgpu`, `cudarc`) so headless CPU builds
//! of `omp-core` and `omp-fmu` incur zero extra compile or runtime weight.

pub mod locate;
pub mod shm;
pub mod spawn;
pub mod telemetry;

pub use locate::{
    CREATE_NO_WINDOW, exe_name, gpu_search_dirs, helper_search_dirs, locate_gpu, locate_helper_standalone,
    package_roots, resolve_helper_cmd,
};
pub use shm::{
    DEFAULT_SHM_TOTAL_BYTES, MAX_SHM_TOTAL_BYTES, MIN_SHM_TOTAL_BYTES, PAGE_ALIGN, PAYLOAD_ALIGN,
    SHM_THRESHOLD_BYTES, ShmChannel, ShmRx, ShmTx, align_up, create_file_pair, create_pair,
};
pub use telemetry::{GpuDeviceTelemetry, HelperGpuTelemetry};
