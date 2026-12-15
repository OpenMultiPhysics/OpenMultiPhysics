//! Original WBM application example 'Two rooms coupled by a doorway', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // two rooms (3 x 3 x 2.5 m and 2.5 x 2 x 2.5 m) connected by a 0.9 x 2.1 m doorway (0.2 m deep); rigid walls except the
    // floors (impedance 8 rho c); the blocks touch, so their faces are split and coupled automatically
    let block = |name: &str, lo: [f64; 3], hi: [f64; 3]| -> super::AcPart {
        super::ac_part_geom("ac_block", name, vec![], super::box_cavity_asset(name, lo, hi))
    };
    let floor = |name: &str| -> super::AcPart { super::ac_wall(name, vec![("bc", ch("Impedance")), ("z_rel", n(8.0))]) };
    let source = super::ac_part("ac_source", "Volume source", vec![("pos", v3(0.7, 0.6, 1.2)), ("strength", n(1e-3)), ("skind", ch("Volume velocity (m³/s)"))]);
    super::wbm_map_geom(
        "two_rooms",
        super::ac_cavity("3D"),
        None,
        vec![
            block("Room 1", [0.0, 0.0, 0.0], [3.0, 3.0, 2.5]),
            block("Doorway", [3.0, 1.0, 0.0], [3.2, 1.9, 2.1]),
            block("Room 2", [3.2, 0.5, 0.0], [5.7, 2.5, 2.5]),
            floor("Floor 1"),
            floor("Floor 2"),
            source,
        ],
        &[(3, Some(0), "z min"), (4, Some(2), "z min")],
    )
}
