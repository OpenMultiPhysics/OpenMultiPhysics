//! Original WBM application example 'Noise barrier with line source', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // sector partition of the fluid around the barrier (Bergen 2010, "Wave based modelling techniques for unbounded acoustic problems"): sectors of at most 30 degrees
    let mut dom = super::ac_dom2(1.0);
    dom.push(("partition", ch("Sectors around the obstacle (2D)")));
    dom.push(("span", n(30.0)));
    super::wbm_map("barrier", dom, vec![super::ac_rect2("Barrier", [0.0, 0.0], [0.1, 1.4], "Rigid"), super::ac_monopole("Line source", [-0.5, 0.1, 0.0], 1.0)])
}
