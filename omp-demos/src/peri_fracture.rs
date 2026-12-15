#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    super::peri_elastic::peri_impact(
        "Peridynamic fracture",
        "After demo_PERI_fracture: a stiff, brittle peridynamic slab (bonds break beyond 0.5 % stretch) is shattered by a fast sphere; the 'broken bond fraction' channel tracks the damage. (Coarser than the Chrono demo so that it runs in seconds.) Check: s0 = 0.005 with K = 2E / 3 = 200 MPa and the horizon delta = 1.6 * 0.2 m = 0.32 m corresponds to the fracture energy G0 = 9 K delta s0^2 / 5 = 2.9 kJ/m^2 (s0 = sqrt(5 G0 / (9 K delta))). Run: no bond breaks before the impact (0 at 0.02 s), 2695 are broken at 0.03 s and 7463 of 12074 (61.8 %) at 0.12 s.",
        "Bond-based (ChMatterPeriBB)",
        3e8,
        0.005,
        0.2,
        -30.0,
        0.12,
        5e-5,
    )
}
