//! Original WBM application example 'Rigid sphere (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    let mut p = super::wbm_map("sphere_rigid", super::ac_dom3(0.0), vec![super::ac_sphere3("Sphere", [0.0; 3], 0.5, "Rigid"), super::ac_wave([1.0, 0.0, 0.0])]);
    p.description.push_str(" Check: the series p = sum (2n + 1) i^n [j_n(kr) - j_n'(ka) / h_n'(ka) h_n(kr)] P_n(cos theta) (a = 0.5 m, 1 Pa) gives SPL at (-1, 0, 0) of 91.008 / 89.139 / 92.868 / 88.915 / 92.783 / 90.126 dB and at (1, 0, 0) of 90.988 / 91.868 / 92.451 / 92.782 / 92.997 / 93.142 dB at 20 / 176 / 332 / 488 / 644 / 800 Hz (run: within 0.006 dB).");
    p
}
