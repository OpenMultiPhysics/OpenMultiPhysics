//! Original WBM application example 'Impedance sphere (exact, Bergen §4.3.3)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("impedance_sphere", super::ac_dom3(0.0), vec![("ac_obstacle", "Sphere".into(), vec![("shape", ch("Circle / sphere")), ("radius", n(0.5)), ("bc", ch("Impedance")), ("z_rel", n(2.0))]), super::ac_wave([1.0, 0.0, 0.0])])
}
