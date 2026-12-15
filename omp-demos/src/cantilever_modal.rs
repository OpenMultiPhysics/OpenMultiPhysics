#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Cantilever beam modes",
        "Setup of Chrono's demo_MOD_analysis: a 6 m Euler beam (0.05 × 0.3 m section, E = 100 MPa) welded to a fixed block. Euler-Bernoulli theory gives f1 = 1.875²/(2πL²)·√(EI/ρA) = 0.0709 Hz (weak axis), 0.425 Hz (strong axis).",
    );
    let base = b.add("body", "Base", 80.0, 160.0, &[("density", n(200.0)), ("pos", v3(-0.5, 0.0, 0.0))]);
    b.set_geom(base, box_asset("Base", [0.0; 3], [1.0, 2.0, 2.0], [0.0; 3]));
    b.fix(base, "frame", 80.0, 300.0);
    let beam = b.add(
        "fe_line",
        "Beam",
        320.0,
        160.0,
        &[("element", ch("Euler beam")), ("wy", n(0.05)), ("wz", n(0.3)), ("E", n(100e6)), ("nu", n(0.31)), ("rho", n(1000.0)), ("alpha", n(0.001)), ("beta", n(1e-5))],
    );
    b.set_geom(beam, line_asset(vec![[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], vec![], 6.0 / 20.0));
    b.con(beam, "end A", base, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Modal;
    s.n_modes = 10;
    s.gravity = [0.0; 3];
    b.p
}
