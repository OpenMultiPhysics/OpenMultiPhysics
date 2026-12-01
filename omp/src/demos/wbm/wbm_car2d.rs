//! Original WBM application example '2D car-like cavity (thesis §4.3)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    // vertices: bottom-left, bottom-right, rear window top, roof right, roof left, windscreen bottom
    let cabin = [[0.0, 0.0], [1.5, 0.0], [1.5, 0.75], [1.25, 1.0], [0.5, 1.0], [0.0, 0.5]];
    let block = ("ac_block", "Cabin".to_string(), vec![("shape", ch("Polygon outline (2D)")), ("vertices", Value::Text(super::vertex_text(&cabin)))]);
    // absorbing roof Z = 441 - 1241j Pa s/m as a multiple of the characteristic impedance of the air
    let zc = 340.0 * 1.225;
    let roof = super::ac_edges("Absorbing roof", 4, 0, vec![("bc", ch("Impedance")), ("z_rel", n(441.0 / zc)), ("z_im", n(-1241.0 / zc))]);
    let fire = super::ac_edges("Fire wall", 6, 0, vec![("bc", ch("Normal velocity (vibrating)")), ("vn", n(1.0))]);
    super::wbm_map_linked("car2d", super::ac_cavity("2D"), vec![block, roof, fire], &[(1, 0), (2, 0)])
}
