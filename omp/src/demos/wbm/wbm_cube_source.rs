//! Original WBM application example 'Monopole next to a rigid cube', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("cube_source", super::ac_dom3(0.6), vec![super::ac_box("Cube", [0.0; 3], [0.5, 0.5, 0.5], "Rigid"), ("ac_source", "Monopole".into(), vec![("pos", v3(-0.4, 0.05, 0.05)), ("strength", n(1.0)), ("skind", ch("Amplitude (Pa at 1 m)"))])])
}
