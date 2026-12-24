//! Original WBM application example 'Monopole inside the FE region (exact reference)', built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    // point source inside an empty FE region coupled to the unbounded WB model: exact field is the free-field monopole
    let mut p = super::wbm_map("fe_monopole", super::ac_dom_fe(0.6, 0.3, 0.03, 5), vec![super::ac_monopole("Monopole", [0.08, 0.05, -0.03], 1.0)]);
    p.description = "How large is the error of the coupling between finite elements and the wave based method for a known field? A point source of 1 Pa at 1 m sits inside an empty finite element region, so the exact answer is the free-field monopole.\n\n\
Model: finite element region coupled to the unbounded wave based domain on a truncation sphere; the difference from the free-field monopole measures the discretisation and coupling error.".into();
    p
}
