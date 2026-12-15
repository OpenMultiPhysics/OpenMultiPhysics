//! WBM application example 'Diffraction through a slit in a baffle' after B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 5.2.3; built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // thin rigid baffle y = 0 with a 0.6 m wide slit; the wave arrives from above at 20 degrees off the normal
    let baffle = super::ac_part("ac_baffle", "Baffle with slit", vec![("offset", n(0.0)), ("opening", n(0.6))]);
    let t = 20f64.to_radians();
    super::wbm_map("slit_baffle", super::ac_dom2(0.0), vec![baffle, super::ac_wave([t.sin(), -t.cos(), 0.0])])
}
