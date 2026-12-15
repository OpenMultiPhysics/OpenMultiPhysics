//! Original WBM application example 'Rigid cylinder (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    let mut p = super::wbm_map("cyl_rigid", super::ac_dom2(0.0), vec![super::ac_circle2("Cylinder", [0.0, 0.0], 0.5, "Rigid"), super::ac_wave([1.0, 0.0, 0.0])]);
    p.description.push_str(" Check: the modal series p = sum eps_n i^n [J_n(kr) - J_n'(ka) / H_n'(ka) H_n(kr)] cos(n theta) (a = 0.5 m, 1 Pa) gives SPL at (-1, 0, 0) of 91.362 / 86.544 / 93.485 / 92.632 / 89.208 / 94.684 dB and at (1, 0, 0) of 90.984 / 89.187 / 87.655 / 86.520 / 85.609 / 84.844 dB at 20 / 216 / 412 / 608 / 804 / 1000 Hz (run: within 0.004 dB).");
    p
}
