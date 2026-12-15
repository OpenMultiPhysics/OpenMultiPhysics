//! WBM application example 'Impedance sphere' (exact reference solution) after B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 4.3.3; built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    let sphere = super::ac_part_geom(
        "ac_obstacle",
        "Sphere",
        vec![("bc", ch("Impedance")), ("z_rel", n(2.0))],
        sphere_asset("Sphere", [0.0; 3], 0.5),
    );
    super::wbm_map("impedance_sphere", super::ac_dom3(0.0), vec![sphere, super::ac_wave([1.0, 0.0, 0.0])])
}
