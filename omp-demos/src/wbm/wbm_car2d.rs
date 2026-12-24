//! WBM application example '2D car-like cavity' after B. Pluymers, "Wave based modelling methods for steady-state vibro-acoustics", PhD thesis, KU Leuven, 2006, sec. 4.3; built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    // vertices: bottom-left, bottom-right, rear window top, roof right, roof left, windscreen bottom
    let cabin = [[0.0, 0.0], [1.5, 0.0], [1.5, 0.75], [1.25, 1.0], [0.5, 1.0], [0.0, 0.5]];
    let mut asset = poly_asset("Cabin", cabin.to_vec());
    asset.interfaces = vec![super::poly_edge_iface("roof", &cabin, 4), super::poly_edge_iface("fire wall", &cabin, 6)];
    let block = super::ac_part_geom("ac_block", "Cabin", vec![], asset);
    // absorbing roof Z = 441 - 1241j Pa s/m as a multiple of the characteristic impedance of the air
    let zc = 340.0 * 1.225;
    let roof = super::ac_wall("Absorbing roof", vec![("bc", ch("Impedance")), ("z_rel", n(441.0 / zc)), ("z_im", n(-1241.0 / zc))]);
    let fire = super::ac_wall("Fire wall", vec![("bc", ch("Normal velocity (vibrating)")), ("vn", n(0.001))]);
    let mut p = super::wbm_map_geom("car2d", super::ac_cavity("2D"), None, vec![block, roof, fire], &[(1, Some(0), "roof"), (2, Some(0), "fire wall")]);
    // the map helper sets 6 frequencies, too coarse to show the effect
    p.study.n_freq = 50;
    p.description = "At which frequencies does a car cabin boom? A two-dimensional cabin with a vibrating fire wall and an absorbing roof shows its acoustic resonances in the sound pressure at the driver's side.\n\n\
Model: after B. Pluymers, Wave based modelling methods for steady-state vibro-acoustics, PhD thesis, KU Leuven, 2006, sec. 4.3; a 1.5 x 1 m polygonal cavity, fire wall velocity 1 mm/s, roof impedance 441 - 1241j Pa·s/m; 50 frequencies from 20 to 1000 Hz; microphone at (1, 0.66) m.\n\n\
Check: the first strong peak is at 120 Hz (105 dB), close to the first length mode of a 1.5 m cavity, c/(2L) = 113 Hz; further peaks lie near 360, 580 and 680 Hz (92 to 97 dB).".into();
    p
}
