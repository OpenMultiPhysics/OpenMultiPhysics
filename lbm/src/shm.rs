//! Cross-platform dual-ring SPSC shared-memory bulk transport for `omp-lbm` IPC.
//!
//! Re-exported from `omp_ipc::shm`.

pub use omp_ipc::shm::{
    DEFAULT_SHM_TOTAL_BYTES, MAX_SHM_TOTAL_BYTES, MIN_SHM_TOTAL_BYTES, SHM_THRESHOLD_BYTES, ShmChannel,
};
