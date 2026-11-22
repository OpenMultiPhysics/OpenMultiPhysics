#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    super::peri_elastic::peri_impact(
        "Peridynamic fracture",
        "After demo_PERI_fracture: a stiff, brittle peridynamic slab (bonds break beyond 0.5 % stretch) is shattered by a fast sphere; the 'broken bond fraction' channel tracks the damage. (Coarser than the Chrono demo so that it runs in seconds.)",
        "Bond-based (ChMatterPeriBB)",
        3e8,
        0.005,
        0.2,
        -30.0,
        0.12,
        5e-5,
    )
}
