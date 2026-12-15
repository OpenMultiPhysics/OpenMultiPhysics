//! WBM application example 'Hemisphere on a baffle' (exact reference solution) after B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 5.2.2; built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // rigid sphere (radius 0.5 m) centered on the rigid baffle z = 0: a hemisphere in the half space above it
    let baffle = super::ac_part("ac_baffle", "Rigid baffle", vec![("offset", n(0.0))]);
    super::wbm_map("hemisphere_baffle", super::ac_dom3(0.0), vec![baffle, super::ac_sphere3("Hemisphere", [0.0; 3], 0.5, "Rigid"), super::ac_wave([1.0, 0.3, -0.6])])
}
