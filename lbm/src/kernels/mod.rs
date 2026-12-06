//! CubeCL GPU compute kernels for `omp-lbm`.

pub mod core;
pub mod halo;
pub mod les;
pub mod omp_ibm;
pub mod omp_react;
pub mod omp_scalars;
pub mod omp_thermal;
pub mod selftest;
pub mod thermal;
pub mod voxel;
