//! Lattice Boltzmann engine (`omp-lbm`) built on CubeCL `0.11.4`, an independent implementation
//! written from the published lattice Boltzmann literature listed below.
//!
//! References:
//! - T. Krüger et al., "The Lattice Boltzmann Method: Principles and Practice,"
//!   Springer, 2017.
//! - M. Lehmann et al., "Accuracy and performance of the lattice Boltzmann method
//!   with 64-bit, 32-bit, and customized 16-bit number formats,"
//!   Phys. Rev. E 106, 015308, 2022.
//! - M. Lehmann, "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming
//!   Schemes for the Lattice Boltzmann Method on GPUs," Computation 10(6), 92, 2022.

pub mod domain;
pub mod flags;
pub mod fp16s;
pub mod gpu;
pub mod host;
pub mod kernels;
pub mod lattice;
pub mod protocol;
pub mod shm;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
