//! Original WBM application example 'Monopole next to a rigid cube', built on the model map from acoustic components.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    super::wbm_map("cube_source", super::ac_dom3(0.6), vec![super::ac_box3("Cube", [0.0; 3], [0.5, 0.5, 0.5], "Rigid"), super::ac_monopole("Monopole", [-0.4, 0.05, 0.05], 1.0)])
}
