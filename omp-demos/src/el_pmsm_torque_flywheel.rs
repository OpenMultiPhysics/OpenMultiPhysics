#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// PMSM in torque mode accelerating a flywheel: α = T / J (analytic check).
pub fn build() -> Project {
    let mut b = B::new(
        "PMSM torque control accelerating a flywheel",
        "Drive control study: the FOC controller in torque mode (no speed loop: torque reference → MTPA current references → dq current PI) commands 5 N·m from 0.01 s to 0.3 s to a PMSM whose shaft is a Chrono shaft of 0.05 kg·m². The shaft accelerates at T/J = 100 rad/s², reaching ≈ 29 rad/s (277 rpm) at 0.3 s, then coasts at constant speed. The q-axis current follows from T = 1.5·p·(ψ_f·i_q + (L_d − L_q)·i_d·i_q) (≈ 2 A).",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_pmsm", "Motor", 440.0, 120.0, &[]);
    let torque = FnSpec::Table { pts: vec![[0.0, 0.0], [0.01, 0.0], [0.0101, 5.0], [0.3, 5.0], [0.3001, 0.0], [0.5, 0.0]] };
    let foc = b.add("el_foc", "FOC", 340.0, 20.0, &[("mode", ch("Torque")), ("ref", f(torque)), ("alpha_c", n(400.0)), ("i_max", n(12.0))]);
    let sh = b.add("shaft", "Flywheel", 620.0, 120.0, &[("inertia", n(0.05))]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", sh, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    b.p
}
