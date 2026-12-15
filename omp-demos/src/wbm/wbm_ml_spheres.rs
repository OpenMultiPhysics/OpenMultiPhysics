//! Original WBM application example 'Three rigid spheres (3D)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("ml_spheres", super::ac_dom3(0.0), vec![super::ac_sphere3("Sphere 1", [0.0; 3], 0.3, "Rigid"), super::ac_sphere3("Sphere 2", [1.0, 0.0, 0.0], 0.3, "Rigid"), super::ac_sphere3("Sphere 3", [0.5, 0.85, 0.0], 0.3, "Rigid"), super::ac_wave([0.0, 1.0, 0.0])])
}
