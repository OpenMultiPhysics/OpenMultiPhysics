//! Original WBM application example 'Two rigid cylinders (multiple scattering)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("two_cylinders", super::ac_dom2(0.85), vec![super::ac_circle("Cylinder 1", [-0.45, 0.0, 0.0], 0.2, "Rigid"), super::ac_circle("Cylinder 2", [0.45, 0.0, 0.0], 0.2, "Rigid"), super::ac_wave([0.0, 1.0, 0.0])])
}
