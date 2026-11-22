#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    super::peri_elastic::peri_impact(
        "Peridynamic slab (linear elastic state-based)",
        "Like demo_PERI_elastic with the state-based linear elastic model (ChMatterPeriLinearElastic, Young's modulus and Poisson ratio) and breakable bonds: the slab dents and cracks under the impact.",
        "Linear elastic state-based (ChMatterPeriLinearElastic)",
        30e6,
        0.05,
        4.0 / 15.0,
        -8.0,
        0.6,
        5e-4,
    )
}
