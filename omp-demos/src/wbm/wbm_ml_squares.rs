//! Original WBM application example 'Two square cylinders, one level each', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // two rigid squares far apart; each is a level with sectors (at most 45 degrees) up to its own truncation circle
    let mut dom = super::ac_dom2(0.0);
    dom.push(("levels", ch("One level per obstacle (multi-level WBM)")));
    dom.push(("span", n(45.0)));
    let square = |name: &str, c: [f64; 2], side: f64, trunc: f64| -> super::AcPart {
        let mut p = super::ac_rect2(name, c, [side, side], "Rigid");
        p.params.push(("truncation", n(trunc)));
        p
    };
    super::wbm_map("ml_squares", dom, vec![square("Square 1", [-0.8, 0.0], 0.5, 0.32 * 1.6), square("Square 2", [0.8, 0.3], 0.4, 0.26 * 1.6), super::ac_wave([1.0, -0.4, 0.0])])
}
