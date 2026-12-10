//! Unified Vertex Block Descent (VBD / AVBD) solver crate (`omp-vbd`) built on
//! CubeCL `0.11.4` (`wgpu` Metal/Vulkan/DX12 and `cuda`) and multi-core CPU (`rayon`).
//!
//! References:
//! - A. H. Chen, Z. Liu, Y. Yang, C. Yuksel, "Vertex Block Descent," ACM Trans. Graph. 43(4),
//!   SIGGRAPH 2024.
//! - B. Smith, F. de Goes, T. Kim, "Stable Neo-Hookean Flesh Simulation," ACM Trans. Graph.
//!   37(2), 2018.
//! - A. Van Gelder, "Approximate Simulation of Elastic Membranes by Triangulated Spring Meshes,"
//!   J. Graphics Tools 3(2), 21–41, 1998.
//! - E. Grinspun, A. N. Hirani, M. Desbrun, P. Schröder, "Discrete Shells," ACM SIGGRAPH /
//!   Eurographics Symposium on Computer Animation (SCA), 2003.
//! - M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, D. M. Kaufman,
//!   "Incremental Potential Contact: Intersection- and Inversion-Free, Large-Deformation
//!   Dynamics," ACM Trans. Graph. 39(4), 2020.

pub mod coloring;
pub mod constraints;
pub mod cpu;
pub mod gpu;
pub mod protocol;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
