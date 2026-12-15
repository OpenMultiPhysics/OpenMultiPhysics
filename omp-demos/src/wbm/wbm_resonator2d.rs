//! Original WBM application example 'Helmholtz resonator scatterer', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // C-shaped shell (opening on the left side, facing -x): outer 0.5 m x 0.4 m, wall 4 cm, neck 6 cm wide
    let (x0, x1, y0, y1, t, w) = (-0.25, 0.25, -0.2, 0.2, 0.04, 0.03);
    let shell = [[x0, w], [x0, y1], [x1, y1], [x1, y0], [x0, y0], [x0, -w], [x0 + t, -w], [x0 + t, y0 + t], [x1 - t, y0 + t], [x1 - t, y1 - t], [x0 + t, y1 - t], [x0 + t, w]];
    super::wbm_map("resonator2d", super::ac_dom2(0.45), vec![super::ac_polygon("Resonator shell", &shell, "Rigid"), super::ac_wave([1.0, 0.0, 0.0])])
}
