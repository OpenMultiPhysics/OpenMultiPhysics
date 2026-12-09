//! Host orchestration for `omp-lbm`: lattice state, boundaries, probes, volume forces,
//! and box-filtered slice/volume outputs.

pub mod engine;
pub mod freesurf;
pub mod ibm;
pub mod objects;
pub mod output;
pub mod particles;
pub mod probes;
pub mod react;
pub mod save;
pub mod scalars;
pub mod startup;
pub mod thermal;
