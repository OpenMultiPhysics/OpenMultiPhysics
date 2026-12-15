//! Original WBM application example 'Pulsating cylinder (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    let cyl = super::ac_part_geom(
        "ac_obstacle",
        "Cylinder",
        vec![("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))],
        circle_asset("Cylinder", [0.0, 0.0], 0.3),
    );
    let mut p = super::wbm_map("pulsating_cyl", super::ac_dom2(0.0), vec![cyl]);
    p.description.push_str(" Check: the exact line-source field |p| = rho c v |H0(kr)| / |H1(ka)| (a = 0.3 m, v = 1 mm/s, rho = 1.225, c = 340 m/s) gives SPL at (1, 0, 0) of 69.404 / 77.324 / 77.855 / 77.996 / 78.052 / 78.080 dB at 20 / 216 / 412 / 608 / 804 / 1000 Hz (run: identical to 3 decimals).");
    p
}
