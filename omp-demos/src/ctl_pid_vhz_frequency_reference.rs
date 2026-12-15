#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Speed regulation of an induction motor through the stator frequency of its V/Hz controller (PID Controller -> V/Hz Controller | f_ref).
///
/// Motor: 2.2 kW / 400 V / 50 Hz, 2 pole pairs, inverse-Gamma circuit R_s = 3.7 ohm, R_R = 2.1 ohm, L_sigma = 21 mH, L_M = 224 mH, fan load
/// T = 4.4e-4·w² (6.336 N·m at the set-point r = 120 rad/s). V/Hz law: v_peak = 15 V + (326.6 V - 15 V)·f/50 Hz.
/// The PID output is the frequency reference [Hz]. Steady state (integral action): w = r, so the machine torque equals the load torque
/// and the stator frequency is the root of T_circuit(f, w = r, v(f)) = 4.4e-4·r² of the steady-state equivalent circuit,
///   f* = 39.01 Hz (synchronous frequency p·r/(2π) = 38.20 Hz, slip frequency 0.81 Hz, slip 2.1 %), v_peak = 258.1 V.
pub fn build() -> Project {
    let mut b = B::new(
        "V/Hz drive with a speed PID - the PID output is the stator frequency reference",
        "A 2.2 kW / 400 V / 50 Hz induction motor (2 pole pairs, R_s = 3.7 ohm, R_R = 2.1 ohm, L_σ = 21 mH, L_M = 224 mH, rotor J = 0.015 kg·m², quadratic fan load 4.4e-4·w²) is fed by an averaged inverter under V/Hz control (15 V boost, 50 Hz/s frequency ramp limit). A PID Controller measures the rotor speed and drives the 'f_ref' input of the V/Hz Controller (output 0 to 50 Hz, K_p = 0.3 Hz/(rad/s), K_i = 1.5 Hz/(rad/s·s)), so the open-loop frequency command becomes a closed speed loop. Analytic check: with integral action the speed reaches the set-point r = 120 rad/s, the motor torque equals the fan torque 4.4e-4·r² = 6.336 N·m, and the stator frequency is the root of the steady-state equivalent-circuit torque (inverse-Γ circuit, V/Hz voltage law) at that torque: f* = 39.01 Hz, i.e. 0.81 Hz (slip 2.1 %) above the synchronous frequency p·r/(2π) = 38.20 Hz, at a voltage amplitude of 258.1 V (peak phase).",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 140.0, &[("dc", n(600.0))]);
    let inv = b.add("el_inverter3", "Inverter", 260.0, 140.0, &[("fsw", n(10e3)), ("vdc_nom", n(600.0))]);
    let g = b.add("el_ground", "GND", 60.0, 300.0, &[]);
    let m = b.add("el_induction", "Motor", 480.0, 140.0, &[("load_quad", n(4.4e-4)), ("j", n(0.015)), ("b", n(0.0))]);
    let ctl = b.add("el_vhz", "VHz", 360.0, 20.0, &[("f_ref", fc(0.0)), ("ramp", n(50.0)), ("v_boost", n(15.0))]);
    b.add(
        "ctl_pid",
        "SpeedPID",
        60.0,
        20.0,
        &[
            ("meas", txt("Motor | speed")),
            ("sp", fc(120.0)),
            ("target", txt("VHz | f_ref")),
            ("kp", n(0.3)),
            ("ki", n(1.5)),
            ("u_min", n(0.0)),
            ("u_max", n(50.0)),
        ],
    );
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(ctl, "meas", m, "sense");
    b.con(ctl, "cmd", inv, "cmd");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.0;
    s.dt = 1e-4;
    s.out_dt = 5e-3;
    b.p
}
