//! Original WBM application example 'Rigid sphere via FE–WB (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // rigid sphere (radius 0.3 m) represented by the voxel faces of the FE mesh
    super::wbm_map("fe_sphere", super::ac_dom_fe(0.65, 0.36, 0.03, 4), vec![super::ac_sphere3("Sphere", [0.0; 3], 0.3, "Rigid"), super::ac_wave([1.0, 0.0, 0.0])])
}
