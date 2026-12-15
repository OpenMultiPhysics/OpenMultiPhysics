#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// PMSM speed drive (FOC) rejecting an active load step and reversing through it (four-quadrant operation).
pub fn build() -> Project {
    let mut b = B::new(
        "PMSM speed control - load step and reversal",
        "Drive control study: a 2.2 kW PMSM under field-oriented speed control (speed PI → MTPA → dq current PI → SVPWM, averaged 540 V inverter) drives a Chrono shaft (0.05 kg·m²). At 0.3 s a Chrono Torque Source applies an active load of −8 N·m (a hoist-like load that keeps its direction): the speed dips and the speed PI restores 1000 rpm with the q-axis current rising to carry the load (≈ 3.3 A). At 0.6 s the reference reverses to −1000 rpm: the drive brakes regeneratively (negative DC-link current, see the Vdc current channel), passes zero speed, and in reverse the active load drives the shaft while the motor holds the speed by braking (generating, like lowering a hoist: negative DC-link current again). Compare the FOC speed reference / measured speed and current reference / current channels.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_pmsm", "Motor", 440.0, 120.0, &[]);
    let speed = FnSpec::Table { pts: vec![[0.0, 0.0], [0.02, 0.0], [0.07, 1000.0], [0.6, 1000.0], [0.7, -1000.0], [1.0, -1000.0]] };
    let foc = b.add("el_foc", "FOC", 340.0, 20.0, &[("mode", ch("Speed")), ("ref", f(speed)), ("alpha_c", n(400.0)), ("alpha_s", n(15.0)), ("j_est", n(0.05)), ("i_max", n(12.0))]);
    let sh = b.add("shaft", "Load", 620.0, 120.0, &[("inertia", n(0.05))]);
    let load = b.add("torque_source", "ActiveLoad", 780.0, 120.0, &[("torque", f(FnSpec::Step { t0: 0.3, y0: 0.0, t1: 0.31, y1: -8.0 }))]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", sh, "shaft");
    b.con(load, "out", sh, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 1.0;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    b.p
}
