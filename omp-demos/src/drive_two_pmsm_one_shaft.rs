#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Two identical PMSM / FOC drives on one shaft, each commanding 5 N·m: the torques add, so a flywheel of J = 0.10 kg·m²
/// accelerates at 2·T/J = 100 rad/s², the same as one machine on J = 0.05 kg·m² (`el_pmsm_torque_flywheel`):
/// ω(0.3 s) = 100·(0.3 − 0.01) = 29 rad/s.
pub fn build() -> Project {
    let torque = FnSpec::Table { pts: vec![[0.0, 0.0], [0.01, 0.0], [0.0101, 5.0], [0.3, 5.0], [0.3001, 0.0], [0.5, 0.0]] };
    let mut b = B::new(
        "Two PMSM drives on one shaft - torques add",
        "Two identical drives (DC link, inverter, PMSM and FOC controller in torque mode) are wired to the same 0.10 kg·m² flywheel. Each controller commands 5 N·m from 0.01 s to 0.3 s. The shaft interface of the flywheel then carries the sum of both machine torques, 10 N·m, and the flywheel accelerates at ΣT/J = 100 rad/s², reaching 29 rad/s (277 rpm) at 0.3 s and holding it afterwards (no load). Each machine delivers 5 N·m, and the speed matches the run of a single machine on a 0.05 kg·m² flywheel.",
    );
    let g = b.add("el_ground", "GND", 60.0, 330.0, &[]);
    let sh = b.add("shaft", "Flywheel", 700.0, 230.0, &[("inertia", n(0.10))]);
    for (k, tag) in ["A", "B"].iter().enumerate() {
        let y = 120.0 + 220.0 * k as f32;
        let vdc = b.add("el_vsource", &format!("Vdc{tag}"), 60.0, y, &[("dc", n(540.0))]);
        let inv = b.add("el_inverter3", &format!("Inv{tag}"), 240.0, y, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
        let m = b.add("el_pmsm", &format!("Motor{tag}"), 440.0, y, &[]);
        let foc = b.add("el_foc", &format!("FOC{tag}"), 340.0, y - 100.0, &[("mode", ch("Torque")), ("ref", f(torque.clone())), ("alpha_c", n(400.0)), ("i_max", n(12.0))]);
        b.con(vdc, "p", inv, "dcp");
        b.con(vdc, "n", g, "p");
        b.con(inv, "dcn", g, "p");
        b.con(inv, "a", m, "a");
        b.con(inv, "b", m, "b");
        b.con(inv, "c", m, "c");
        b.con(foc, "meas", m, "sense");
        b.con(foc, "cmd", inv, "cmd");
        b.con(m, "shaft", sh, "shaft");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    b.p
}
