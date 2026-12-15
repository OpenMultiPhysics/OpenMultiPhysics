//! WBM application example 'Piston in a rigid baffle' (exact reference solution) after B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 5.2.1; built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // 1 m wide piston vibrating with 1 m/s in the baffle y = 0 (a strip of the baffle with a velocity condition)
    let baffle = super::ac_part("ac_baffle", "Rigid baffle", vec![("offset", n(0.0))]);
    let piston = super::ac_wall("Piston", vec![("s0", n(-0.5)), ("s1", n(0.5)), ("bc", ch("Normal velocity (vibrating)")), ("vn", n(1.0))]);
    super::wbm_map_geom("piston_baffle", super::ac_dom2(0.6), None, vec![baffle, piston], &[(1, Some(0), "walls")])
}
