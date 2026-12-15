//! Original WBM application example 'Pulsating sphere (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    let sphere = super::ac_part_geom(
        "ac_obstacle",
        "Sphere",
        vec![("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))],
        sphere_asset("Sphere", [0.0; 3], 0.2),
    );
    super::wbm_map("pulsating_sphere", super::ac_dom3(0.0), vec![sphere])
}
