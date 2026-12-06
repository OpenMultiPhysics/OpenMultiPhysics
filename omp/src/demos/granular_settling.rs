//! Granular settling on Chrono::Multicore (after Chrono's btest_MCORE_settling).
#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, MulticoreMode, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Granular settling",
        "After Chrono's btest_MCORE_settling: about 1200 spheres (r = 2 cm, ρ = 2000 kg/m³) generated on a lattice settle in a fixed bin under gravity with smooth (SMC) contact. With this many colliding bodies the model runs on Chrono::Multicore (ChSystemMulticoreSMC: parallel collision detection and solver; Run Setup → Multicore = Auto), about 5 times faster than the standard ChSystemSMC (7–8 s against 37 s on a 14-core machine). The number of OpenMP threads follows the body count (about one per 250 bodies, at least 2, at most the number of cores and 8: 4 threads here; the Threads setting of the Run Setup overrides it). The threads add little at this size: 1 / 2 / 4 / 8 threads took 8.3 / 7.3 / 7.3 / 11.2 s (idle machine, three runs each, spread below 0.2 s), so more than 4 threads are slower; the speed-up comes mostly from the Multicore system itself. Results: bed height, maximum and mean sphere speed, kinetic energy.",
    );
    let bed = b.add(
        "granular",
        "Bed",
        320.0,
        200.0,
        &[("radius", n(0.02)), ("layers", i(6)), ("density", n(2000.0)), ("friction", n(0.4)), ("restitution", n(0.1)), ("young", n(2e6)), ("bin_height", n(0.4))],
    );
    b.set_geom(bed, box_asset("FillVolume", [0.0, 0.0, 0.2], [0.6, 0.6, 0.4], [0.0; 3]));
    b.note(180.0, 80.0, "Spheres + walled bin: one Granular Material component");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 2e-4;
    s.out_dt = 0.01;
    s.multicore = MulticoreMode::Auto;
    b.p
}
