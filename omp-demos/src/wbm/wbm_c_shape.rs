//! WBM application example 'C-shaped scatterer' after B. Bergen, "Wave based modelling techniques for unbounded acoustic problems", PhD thesis, KU Leuven, 2010, sec. 4.3.2; built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    use std::f64::consts::PI;
    // thick circular ring (outer radius 0.5 m, inner 0.35 m) with a 60 degree opening facing +x
    let (ro, ri, gap) = (0.5, 0.35, 30f64.to_radians());
    let n_arc = 20;
    let mut pts = Vec::new();
    for k in 0..=n_arc {
        let t = gap + (2.0 * PI - 2.0 * gap) * k as f64 / n_arc as f64;
        pts.push([ro * t.cos(), ro * t.sin()]);
    }
    for k in (0..=n_arc).rev() {
        let t = gap + (2.0 * PI - 2.0 * gap) * k as f64 / n_arc as f64;
        pts.push([ri * t.cos(), ri * t.sin()]);
    }
    let mut dom = super::ac_dom2(0.62);
    dom.push(("segments", i(32)));
    super::wbm_map("c_shape", dom, vec![super::ac_polygon("C-shaped ring", &pts, "Rigid"), super::ac_wave([-1.0, 0.0, 0.0])])
}
