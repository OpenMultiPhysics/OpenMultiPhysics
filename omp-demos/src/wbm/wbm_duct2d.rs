//! Original WBM application example 'Anechoic duct (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    let mut p = super::wbm_map_geom(
        "duct2d",
        super::ac_cavity("2D"),
        Some(super::rect_cavity_asset("Duct", [0.0, 0.0], [2.0, 0.3])),
        vec![
            super::ac_wall("Piston", vec![("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))]),
            super::ac_wall("Anechoic end", vec![("bc", ch("Absorbing (ρc)"))]),
        ],
        &[(0, None, "x min"), (1, None, "x max")],
    );
    p.description.push_str(" Check: a pure travelling plane wave has |p| = rho c v = 1.225 * 340 * 1 mm/s = 0.4165 Pa at every point and frequency, i.e. SPL = 20 log10(0.4165 / sqrt(2) / 20 uPa) = 83.36 dB (run: 83.361 dB at 20 Hz to 1 kHz).");
    p
}
