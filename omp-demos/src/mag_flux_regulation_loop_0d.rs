#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Flux regulation of a 0D magnetic circuit: a flux probe feeds an integral controller that sets the winding current.
/// Parameters: N = 100 turns, one 1 mm air gap of 4 cm^2 (R = g / (mu0 A) = 1.989e6 1/H), set-point 0.1 mWb,
/// integral gain 4e6 A/(Wb s), 1 ms control step.
/// Analytic check: Phi = N I / R, so the loop settles at I = Phi_sp R / N = 1.989 A with the loop time constant
/// 1 / (ki N / R) = 5 ms (a discrete loop gain of 0.2 per step).
pub fn build() -> Project {
    let mut b = B::new(
        "Flux regulation through a probe signal (0D magnetics + control)",
        "A 100-turn winding (current-driven, r = 1 Ω) magnetizes one 1 mm air gap of 4 cm² (R = g / (μ₀ A) = 1.989·10⁶ 1/H). The 'out' interface of a series flux probe is wired to the measurement input of a gain-scheduled PID block used as a pure integral controller (K_i = 4·10⁶ A/(Wb·s)), whose set-point is a constant 0.1 mWb from a gain block, and a signal actuator writes the controller output into the winding current. Analytic check: Φ = N I / R, so the loop settles where Φ = 0.1 mWb, i.e. I = Φ_sp R / N = 1.989 A, with the time constant 1 / (K_i N / R) = 5 ms (loop gain 0.2 per 1 ms step), and the opposite set-point −0.1 mWb gives −1.989 A.",
    );

    let coil = b.add("mag_mmf", "Coil", 280.0, 100.0, &[("N", n(100.0)), ("r", n(1.0)), ("i_src", f(FnSpec::Const { v: 0.0 }))]);
    let gap = b.add("mag_reluctance", "Gap", 280.0, 260.0, &[("gap", n(1.0e-3)), ("area", n(4.0e-4))]);
    let probe = b.add("mag_flux_probe", "Probe", 480.0, 260.0, &[("area", n(4.0e-4))]);
    let mref = b.add("mag_ground", "MagRef", 380.0, 400.0, &[]);
    let sp = b.add("ctl_gain", "Setpoint", 480.0, 60.0, &[("gain", n(0.0)), ("bias", n(1.0e-4))]);
    let reg = b.add(
        "ctl_pid_gs",
        "Regulator",
        680.0,
        140.0,
        &[
            ("sched_pts", txt("0, 1")),
            ("kp_pts", txt("0, 0")),
            ("ki_pts", txt("4e6, 4e6")),
            ("kd_pts", txt("0, 0")),
            ("kd_tau", n(0.0)),
            ("u_min", n(-10.0)),
            ("u_max", n(10.0)),
        ],
    );
    let act = b.add("ctl_actuator", "Drive", 880.0, 140.0, &[("target", txt("Coil | i_src"))]);

    b.con(mref, "m", coil, "a");
    b.con(coil, "b", gap, "a");
    b.con(gap, "b", probe, "a");
    b.con(probe, "b", mref, "m");
    b.con(probe, "out", reg, "meas");
    b.con(sp, "out", reg, "sp");
    b.con(reg, "out", act, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.05;
    s.dt = 1.0e-3;
    s.out_dt = 1.0e-3;
    s.gravity = [0.0; 3];
    b.p
}
