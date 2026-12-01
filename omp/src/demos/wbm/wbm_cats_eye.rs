//! Original WBM application example 'Cat's eye scattering (Bergen §4.3.4)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    // rigid sphere of radius 0.5 m with one octant removed (the re-entrant corner is a retro-reflector),
    // meshed with finite elements and coupled to outgoing waves on the truncation sphere (radius 1 m)
    let cut = ("ac_cutout", "Missing octant".to_string(), vec![("center", v3(0.3, 0.3, 0.3)), ("size", v3(0.6, 0.6, 0.6))]);
    super::wbm_map("cats_eye", super::ac_dom_fe(1.0, 0.56, 0.05, 4), vec![super::ac_circle("Sphere", [0.0; 3], 0.5, "Rigid"), cut, super::ac_wave([-1.0, -1.0, -1.0])])
}
