//! Original WBM application example 'Monopole inside the FE region (exact reference)', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    // point source inside an empty FE region coupled to the unbounded WB model: exact field is the free-field monopole
    super::wbm_map("fe_monopole", super::ac_dom_fe(0.6, 0.3, 0.03, 5), vec![super::ac_monopole("Monopole", [0.08, 0.05, -0.03], 1.0)])
}
