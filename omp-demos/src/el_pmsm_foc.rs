#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// PMSM (generic 2.2 kW interior-magnet data) with field-oriented speed control, 540 V link, averaged inverter,
/// driving a Chrono flywheel (m = 9.8 kg, r = 0.1 m) on a revolute hinge through a shaft.
pub fn build() -> Project {
    let mut b = B::new(
        "PMSM drive with FOC and a Chrono flywheel",
        "Electric drive co-simulated with Chrono: a 540 V DC link feeds a three-phase inverter (averaged model; set it to 'Switching' for PWM with IGBT losses) and a permanent-magnet synchronous motor under field-oriented control (speed PI → MTPA current references → dq current PI with decoupling → SVPWM). The motor shaft interface is wired to a Chrono shaft that drives a flywheel on a hinge (ChShaftBodyRotation). The circuit is advanced in sub-steps inside each Chrono step; the motor torque is applied to the shaft and the shaft speed read back. Speed reference 0 → 1500 rpm at 0.02 s; the drive accelerates at the 12 A current limit (30.9 N·m on the MTPA curve, i_d = −3.35 A, i_q = 11.52 A; total inertia ≈ 0.051 kg·m²: 0.049 flywheel + 0.002 shaft). Voltage limit: at 12 A the stator flux is ≈ 0.73 Wb, so full current needs ≈ 377 V phase amplitude at 1500 rpm while the 540 V link gives ≈ 296 V (0.95·V_dc/√3); full current is available up to ≈ 1150 rpm, and the speed loop lowers the current as the speed approaches the reference (switch on field weakening in the FOC to extend the range).",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_pmsm", "Motor", 440.0, 120.0, &[]);
    let foc = b.add(
        "el_foc",
        "FOC",
        340.0,
        20.0,
        &[("ref", f(FnSpec::Step { t0: 0.02, y0: 0.0, t1: 0.03, y1: 1500.0 })), ("alpha_c", n(400.0)), ("alpha_s", n(20.0)), ("j_est", n(0.051)), ("i_max", n(12.0))],
    );
    let s1 = b.add("shaft", "MotorShaft", 600.0, 40.0, &[("inertia", n(0.002))]);
    let sb = b.add("shaft_body", "ShaftToFlywheel", 740.0, 120.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let fw = b.add("body", "Flywheel", 880.0, 40.0, &[("density", n(7800.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    b.set_geom(fw, cyl_asset("Flywheel", [0.0, 0.0, -0.02], [0.0, 0.0, 0.02], 0.1));
    let gnd = b.add("ground", "Frame", 1020.0, 200.0, &[]);
    let rev = b.add("revolute", "Bearing", 880.0, 200.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", s1, "shaft");
    b.con(sb, "shaft", s1, "shaft");
    b.con(sb, "body", fw, "frame");
    b.con(rev, "A", fw, "frame");
    b.con(rev, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.4;
    s.dt = 1e-3;
    s.out_dt = 2e-3;
    b.p
}
