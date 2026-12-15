#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    super::peri_elastic::peri_impact(
        "Peridynamic slab (bond-based implicit, fracture)",
        "After demo_PERI_implicit: a slab of the implicit bond-based material (ChMatterPeriBBimplicit, bulk modulus 300 MPa as in the Chrono demo, i.e. E = 450 MPa, Poisson ratio 1/4), clamped along one edge, is hit by a heavy sphere at 8 m/s. Bonds stretched beyond s0 = 0.005 fracture and break at 2 s0. The critical stretch follows from the fracture energy, s0 = sqrt(5 G0 / (9 K delta)) with the bulk modulus K = 300 MPa and the horizon delta = 1.6 * 0.267 m = 0.427 m, so s0 = 0.005 means G0 = 9 K delta s0^2 / 5 = 5.8 kJ/m^2 (large, because the lattice is coarse). Check: no bond breaks before the sphere touches the slab (about 0.09 s); the first ones break at 0.10 s and by 0.2 s 185 of the 4344 bonds (4.3 %) are broken around the impact. The state-based ChMatterPeriLinearElastic ignores max_stretch (its bonds never break), which is why this example uses the bond-based implicit material.",
        "Bond-based implicit (ChMatterPeriBBimplicit)",
        450e6,
        0.005,
        4.0 / 15.0,
        -8.0,
        0.2,
        2e-3,
    )
}
