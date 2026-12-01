//! Original WBM application example 'Two rooms coupled by a doorway', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    // two rooms (3 x 3 x 2.5 m and 2.5 x 2 x 2.5 m) connected by a 0.9 x 2.1 m doorway (0.2 m deep); rigid walls except the
    // floors (impedance 8 rho c); the blocks touch, so their faces are split and coupled automatically
    let block = |name: &str, lo: [f64; 3], hi: [f64; 3]| -> AcPart { ("ac_block", name.into(), vec![("shape", ch("Box")), ("lo", v3(lo[0], lo[1], lo[2])), ("hi", v3(hi[0], hi[1], hi[2]))]) };
    let floor = |name: &str| -> AcPart { ("ac_wall", name.into(), vec![("face", ch("z min")), ("bc", ch("Impedance")), ("z_rel", n(8.0))]) };
    let source = ("ac_source", "Volume source".to_string(), vec![("pos", v3(0.7, 0.6, 1.2)), ("strength", n(1e-3)), ("skind", ch("Volume velocity (m³/s)"))]);
    super::wbm_map_linked(
        "two_rooms",
        super::ac_cavity("3D"),
        vec![block("Room 1", [0.0, 0.0, 0.0], [3.0, 3.0, 2.5]), block("Doorway", [3.0, 1.0, 0.0], [3.2, 1.9, 2.1]), block("Room 2", [3.2, 0.5, 0.0], [5.7, 2.5, 2.5]), floor("Floor 1"), floor("Floor 2"), source],
        &[(3, 0), (4, 2)],
    )
}
