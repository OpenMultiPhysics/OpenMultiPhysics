//! Original WBM application example 'Sonic crystal: 5×5 rigid cylinders', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, Value};

pub fn build() -> Project {
    // 5 x 5 array of rigid cylinders (radius 5 cm, lattice constant 15 cm); every cylinder is its own level
    let (r, a) = (0.05, 0.15);
    let mut dom = super::ac_dom2(0.0);
    dom.push(("levels", ch("One level per obstacle (multi-level WBM)")));
    let mut parts = vec![];
    for k in 0..5 {
        for j in 0..5 {
            let (x, y) = ((k as f64 - 2.0) * a, (j as f64 - 2.0) * a);
            parts.push(super::ac_circle(&format!("Rod {}{}", k + 1, j + 1), [x, y, 0.0], r, "Rigid"));
        }
    }
    parts.push(super::ac_wave([1.0, 0.0, 0.0]));
    super::wbm_map("ml_crystal", dom, parts)
}
