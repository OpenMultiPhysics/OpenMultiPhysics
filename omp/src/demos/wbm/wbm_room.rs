//! Original WBM application example 'Room with absorbing wall', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("room", vec![("adim", ch("3D")), ("region", ch("Bounded (cavity)")), ("lo", v3(0.0, 0.0, 0.0)), ("hi", v3(3.0, 2.0, 2.4))], vec![("ac_wall", "Absorbing wall".into(), vec![("face", ch("x max")), ("bc", ch("Impedance")), ("z_rel", n(3.0))]), ("ac_source", "Source".into(), vec![("pos", v3(0.4, 0.3, 0.5)), ("strength", n(1e-3)), ("skind", ch("Volume velocity (m³/s)"))])])
}
