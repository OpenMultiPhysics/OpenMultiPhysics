#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Induction motor under V/Hz control driving a Chrono shaft, loaded by a Chrono brake.
pub fn build() -> Project {
    let mut b = B::new(
        "Induction motor V-Hz with a Chrono brake load",
        "Drive study: a 2.2 kW induction motor under open-loop V/Hz control (0 → 50 Hz in 1 s) runs up a Chrono shaft (0.03 kg·m²) and settles near synchronous speed (157 rad/s). At 1.5 s a Chrono brake (ChShaftsClutch to ground) applies 10 N·m: without speed feedback the rotor slows by the slip needed for that torque (a few percent) and the stator current rises. Shows open-loop scalar control, slip and the machine's torque–speed behavior with a Chrono load.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(600.0))]);
    let inv = b.add("el_inverter3", "Inverter", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(600.0))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_induction", "Motor", 440.0, 120.0, &[]);
    let ctl = b.add("el_vhz", "VHz", 340.0, 20.0, &[("f_ref", f(FnSpec::Const { v: 50.0 })), ("ramp", n(50.0)), ("v_boost", n(15.0))]);
    let sh = b.add("shaft", "Load", 620.0, 120.0, &[("inertia", n(0.03))]);
    let br = b.add("brake", "Brake", 780.0, 120.0, &[("tmax", n(10.0)), ("modulation", f(FnSpec::Step { t0: 1.5, y0: 0.0, t1: 1.6, y1: 1.0 }))]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(ctl, "meas", m, "sense");
    b.con(ctl, "cmd", inv, "cmd");
    b.con(m, "shaft", sh, "shaft");
    b.con(br, "shaft", sh, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    // brake slip needs an iterative VI solver (direct solvers lock the brake)
    s.solver = Some(omp_core::model::LinearSolver::Psor);
    s.t_end = 2.5;
    s.dt = 2e-4;
    s.out_dt = 5e-3;
    b.p
}
