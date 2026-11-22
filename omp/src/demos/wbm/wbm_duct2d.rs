//! Original WBM application example 'Anechoic duct (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("duct2d", vec![("adim", ch("2D")), ("region", ch("Bounded (cavity)")), ("lo", v3(0.0, 0.0, 0.0)), ("hi", v3(2.0, 0.3, 0.0))], vec![("ac_wall", "Piston".into(), vec![("face", ch("x min")), ("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))]), ("ac_wall", "Anechoic end".into(), vec![("face", ch("x max")), ("bc", ch("Absorbing (ρc)"))])])
}
