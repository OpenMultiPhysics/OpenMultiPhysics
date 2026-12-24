//! CubeCL GPU compute kernels for `omp-lbm`.

pub mod compressible;
pub mod core;
pub mod freesurf;
pub mod halo;
pub mod les;
pub mod refine;
pub mod omp_ibm;
pub mod omp_react;
pub mod omp_scalars;
pub mod omp_thermal;
pub mod particles;
pub mod selftest;
pub mod slip;
pub mod thermal;
pub mod voxel;
