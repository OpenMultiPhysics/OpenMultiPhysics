//! Original WBM application example 'Two rooms coupled by a doorway', built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    // two rooms (3 x 3 x 2.5 m and 2.5 x 2 x 2.5 m) connected by a 0.9 x 2.1 m doorway (0.2 m deep); rigid walls except the
    // floors (impedance 8 rho c); the blocks touch, so their faces are split and coupled automatically
    let block = |name: &str, lo: [f64; 3], hi: [f64; 3]| -> super::AcPart {
        super::ac_part_geom("ac_block", name, vec![], super::box_cavity_asset(name, lo, hi))
    };
    let floor = |name: &str| -> super::AcPart { super::ac_wall(name, vec![("bc", ch("Impedance")), ("z_rel", n(8.0))]) };
    let source = super::ac_part("ac_source", "Volume source", vec![("pos", v3(0.7, 0.6, 1.2)), ("strength", n(1e-3)), ("skind", ch("Volume velocity (m³/s)"))]);
    let mut p = super::wbm_map_geom(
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
    );
    // 2 Hz steps (the map helper sets 6 frequencies); the offset of 0.5 Hz avoids 68.0 Hz, where the model is singular
    p.study.n_freq = 66;
    p.study.f_min = 20.5;
    p.study.f_max = 150.5;
    p.description = "How much of a bass source in one room reaches the next room through an open doorway? Room modes of both rooms show as peaks and dips of the pressure at one microphone in each room.\n\n\
Model: rooms of 3 x 3 x 2.5 m and 2.5 x 2 x 2.5 m joined by a 0.9 x 2.1 m doorway, rigid walls, floors of impedance 8 ρc, a volume velocity source of 1 L/s in the first room; 66 frequencies from 20.5 to 150.5 Hz.\n\n\
Results: in the source room peaks near 57, 115 and 139 to 147 Hz (78 to 82 dB) and a dip near 87 Hz (37 dB); in the receiving room peaks near 59 Hz (72 dB) and 139 Hz (74 dB) and a dip of 34 dB near 103 Hz. Limit: at exactly 68.0 Hz = c/(2 x 2.5 m), where the first height mode cuts on, the wave model is singular and the analysis stops without results, so the sweep does not include that frequency.".into();
    p
}
