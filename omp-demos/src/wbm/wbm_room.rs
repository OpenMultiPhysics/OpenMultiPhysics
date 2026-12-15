//! Original WBM application example 'Room with absorbing wall', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    let mut p = super::wbm_map_geom(
        "room",
        super::ac_cavity("3D"),
        Some(super::box_cavity_asset("Room", [0.0, 0.0, 0.0], [3.0, 2.0, 2.4])),
        vec![
            super::ac_wall("Absorbing wall", vec![("bc", ch("Impedance")), ("z_rel", n(3.0))]),
            super::ac_part("ac_source", "Source", vec![("pos", v3(0.4, 0.3, 0.5)), ("strength", n(1e-3)), ("skind", ch("Volume velocity (m³/s)"))]),
        ],
        &[(0, None, "x max")],
    );
    p.description.push_str(" Check: rigid-walled modes f = (c/2) sqrt((nx/3)^2 + (ny/2)^2 + (nz/2.4)^2) give axial modes at 56.7 Hz (x), 85.0 Hz (y), 70.8 Hz (z), damped by the Z = 3 rho c wall.");
    p
}
