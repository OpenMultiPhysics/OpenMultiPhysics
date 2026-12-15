//! Original WBM application example 'Rigid square cylinder', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // sector partition (Bergen 2010, "Wave based modelling techniques for unbounded acoustic problems"; sectors of at most 45 degrees) between the square and the truncation circle (R = 0.6 m)
    let mut dom = super::ac_dom2(0.6);
    dom.push(("partition", ch("Sectors around the obstacle (2D)")));
    dom.push(("span", n(45.0)));
    super::wbm_map("square_rigid", dom, vec![super::ac_rect2("Square", [0.0, 0.0], [0.6, 0.6], "Rigid"), super::ac_wave([30f64.to_radians().cos(), 30f64.to_radians().sin(), 0.0])])
}
