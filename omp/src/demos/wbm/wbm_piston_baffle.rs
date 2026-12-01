//! Original WBM application example 'Piston in a rigid baffle (exact, Bergen §5.2.1)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    // 1 m wide piston vibrating with 1 m/s in the baffle y = 0 (a strip of the baffle with a velocity condition)
    let baffle = ("ac_baffle", "Rigid baffle".to_string(), vec![("offset", n(0.0))]);
    let piston = ("ac_wall", "Piston".to_string(), vec![("face", ch("Baffle strip (2D)")), ("s0", n(-0.5)), ("s1", n(0.5)), ("bc", ch("Normal velocity (vibrating)")), ("vn", n(1.0))]);
    super::wbm_map_linked("piston_baffle", super::ac_dom2(0.6), vec![baffle, piston], &[(1, 0)])
}
