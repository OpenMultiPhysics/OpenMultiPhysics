//! Original WBM application example 'Pulsating sphere (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("pulsating_sphere", super::ac_dom3(0.0), vec![("ac_obstacle", "Sphere".into(), vec![("shape", ch("Circle / sphere")), ("radius", n(0.2)), ("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))])])
}
