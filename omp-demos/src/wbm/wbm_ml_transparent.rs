//! WBM application example 'Cylinder + transparent level' (exact reference solution) after B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 6.3.1; built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    // rigid cylinder (level 1) and an acoustically transparent disc (radius 0.4 m at x = 1.5 m, level 2): the exact
    // rigid-cylinder solution must not change
    let mut dom = super::ac_dom2(0.0);
    dom.push(("levels", ch("One level per obstacle (multi-level WBM)")));
    let level = super::ac_part("ac_level", "Transparent level", vec![("center", v3(1.5, 0.0, 0.0)), ("radius", n(0.4))]);
    let t = 30f64.to_radians();
    let mut p = super::wbm_map("ml_transparent", dom, vec![super::ac_circle2("Cylinder", [0.0, 0.0], 0.5, "Rigid"), level, super::ac_wave([t.cos(), t.sin(), 0.0])]);
    p.description = "Does a second, acoustically transparent truncation level leave the solution unchanged? A rigid cylinder stands in a plane wave, with an empty disc beside it that must not disturb the sound field.\n\n\
Model: validation of the multi-level wave based method (Bergen 2010, sec. 6.3.1): a rigid cylinder of radius 0.5 m (level 1) and a transparent disc of radius 0.4 m at x = 1.5 m (level 2) in one bounded subdomain; outside both circles the pressure is the sum of the two outgoing expansions. The exact reference is the series solution of the rigid cylinder.".into();
    p
}
