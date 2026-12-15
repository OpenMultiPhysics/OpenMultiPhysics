//! WBM application example 'Cylinder + transparent level' (exact reference solution) after B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 6.3.1; built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // rigid cylinder (level 1) and an acoustically transparent disc (radius 0.4 m at x = 1.5 m, level 2): the exact
    // rigid-cylinder solution must not change
    let mut dom = super::ac_dom2(0.0);
    dom.push(("levels", ch("One level per obstacle (multi-level WBM)")));
    let level = super::ac_part("ac_level", "Transparent level", vec![("center", v3(1.5, 0.0, 0.0)), ("radius", n(0.4))]);
    let t = 30f64.to_radians();
    super::wbm_map("ml_transparent", dom, vec![super::ac_circle2("Cylinder", [0.0, 0.0], 0.5, "Rigid"), level, super::ac_wave([t.cos(), t.sin(), 0.0])])
}
