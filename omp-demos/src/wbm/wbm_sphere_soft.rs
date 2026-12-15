//! Original WBM application example 'Sound-soft sphere (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("sphere_soft", super::ac_dom3(0.0), vec![super::ac_sphere3("Sphere", [0.0; 3], 0.5, "Sound-soft (p = 0)"), super::ac_wave([1.0, 0.0, 0.0])])
}
