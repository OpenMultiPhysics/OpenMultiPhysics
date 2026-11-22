//! Original WBM application example 'Pulsating cylinder (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("pulsating_cyl", super::ac_dom2(0.0), vec![("ac_obstacle", "Cylinder".into(), vec![("shape", ch("Circle / sphere")), ("radius", n(0.3)), ("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))])])
}
