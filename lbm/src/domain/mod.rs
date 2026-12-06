//! Multi-GPU and intra-GPU Cartesian sub-domain decomposition, sequential axis-by-axis
//! Esoteric Pull halo scheduling, and deterministic `0..S-1` global reductions
//! (`docs/design/lbm_engine.md` §11).

pub mod decomp;
pub mod exchanger;
pub mod halo;
pub mod reduce;
pub mod runtime;
