//! Harmonic response of a clamped plate (steady-state frequency-domain study).
#![allow(unused_imports)]
use super::*;
use omp_core::geom::GeomOp;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Harmonic response of a clamped plate",
        "Steady-state frequency-domain study: an aluminium plate (0.6 × 0.4 m, 4 mm, Reissner shells) clamped along one edge is driven by a harmonic force of 1 N at a free corner, swept from 2 to 150 Hz. Results: amplitude and phase spectra of the tip displacement (Spectra tab: resonance peaks of the first bending and torsion modes, damped by the structural loss factor η = 0.02) and the operating deflection shapes at the peaks (Modes tab). Compare with the Clamped plate vibration modes example.",
    );
    let sh = b.add("fe_shell", "Plate", 320.0, 200.0, &[("element", ch("Reissner shell (4-node)")), ("t", n(0.004)), ("E", n(7e10)), ("nu", n(0.33)), ("rho", n(2700.0)), ("gravity", Value::Bool(false))]);
    b.set_geom(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.3, 0.2]), size: pv2([0.6, 0.4]), angle_deg: pnum(0.0) })],
            vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), near_iface("corner", [0.6, 0.4, 0.0]), near_iface("tip center", [0.6, 0.2, 0.0])],
            0.05,
        ),
    );
    b.fix(sh, "root", 120.0, 200.0);
    let f = b.add("force", "Shaker", 520.0, 120.0, &[("dir", v3(0.0, 0.0, 1.0))]);
    b.con(f, "to", sh, "corner");
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 2.0;
    s.f_max = 150.0;
    s.n_freq = 300;
    s.freq_log = true;
    s.loss_factor = 0.02;
    b.p
}
