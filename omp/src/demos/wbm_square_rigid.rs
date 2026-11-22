//! Original WBM application example 'Rigid square cylinder', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("square_rigid", super::ac_dom2(0.6), vec![super::ac_box("Square", [0.0; 3], [0.6, 0.6, 0.0], "Rigid"), super::ac_wave([30f64.to_radians().cos(), 30f64.to_radians().sin(), 0.0])])
}
