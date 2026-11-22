//! Granular settling on Chrono::Multicore (after Chrono's btest_MCORE_settling).
#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, MulticoreMode, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Granular settling",
        "After Chrono's btest_MCORE_settling: about 1200 spheres (r = 2 cm, ρ = 2000 kg/m³) generated on a lattice settle in a fixed bin under gravity with smooth (SMC) contact. With this many colliding bodies the model runs on Chrono::Multicore (ChSystemMulticoreSMC: parallel collision detection and solver; Run Setup → Multicore = Auto), many times faster than the standard ChSystemSMC. Results: bed height, maximum and mean sphere speed, kinetic energy.",
    );
    b.add(
        "granular",
        "Bed",
        320.0,
        200.0,
        &[("lo", v3(-0.3, -0.3, 0.0)), ("hi", v3(0.3, 0.3, 0.4)), ("radius", n(0.02)), ("layers", i(6)), ("density", n(2000.0)), ("friction", n(0.4)), ("restitution", n(0.1)), ("young", n(2e6)), ("bin_height", n(0.4))],
    );
    b.note(180.0, 80.0, "Spheres + walled bin: one Granular Material component");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 2e-4;
    s.out_dt = 0.01;
    s.multicore = MulticoreMode::Auto;
    b.p
}
