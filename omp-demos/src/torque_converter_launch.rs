#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, LinearSolver, Project, StudyKind, Value};

/// A speed-controlled engine drives a load through a torque converter whose stator is held by a jamming one-way clutch.
pub fn build() -> Project {
    let mut b = B::new(
        "Torque converter with a one-way stator clutch",
        "An engine ramps its output shaft to 150 rad/s in 0.2 s and drives a 1 kg m2 load shaft through a torque converter (ChShaftsTorqueConverter) whose stator is anchored to the frame by a jamming one-way clutch; a load torque of 150 N m is applied at 0.5 s (ramped over 0.1 s). Converter data: capacity factor K = 15 rad/s / sqrt(N m) at all speed ratios SR = turbine speed / impeller speed, torque ratio TR = 2 - SR (2 at stall, 1 at the coupling point). The impeller takes T_p = (w_p / K)^2 = (150 / 15)^2 = 100 N m, the turbine delivers T_t = TR T_p = 100 (2 - SR) N m and the stator reaction is T_t - T_p. Check: the turbine settles where T_t equals the load, 100 (2 - SR) = 150, so SR = 0.5, w_t = 75 rad/s (run: 74.9998 rad/s), the engine torque is 100 N m (run: 100.0), its power 15 kW, and the clutch carries the stator torque 50 N m (run: 50.0 N m, with zero slip speed in the locked direction). The stator torque T_t - T_p = 100 (1 - SR) N m is positive below the coupling point (SR = 1), where the sprag locks, and vanishes at SR = 1. Slip of the one-way clutch is a one-sided constraint, so an iterative variational-inequality solver (APGD) is used.",
    );
    let frame = b.add("shaft_ground", "Frame", 60.0, 340.0, &[]);
    let engine = b.add("motor_speed", "Engine", 180.0, 160.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.2, y1: 150.0 }))]);
    let pump = b.add("shaft", "Pump", 340.0, 160.0, &[("inertia", n(0.2))]);
    let conv = b.add(
        "torque_converter",
        "Converter",
        520.0,
        160.0,
        &[
            ("capacity", f(FnSpec::Table { pts: vec![[0.0, 15.0], [1.0, 15.0]] })),
            ("torque_ratio", f(FnSpec::Table { pts: vec![[0.0, 2.0], [1.0, 1.0]] })),
        ],
    );
    let turbine = b.add("shaft", "Turbine", 700.0, 160.0, &[("inertia", n(1.0))]);
    let load = b.add("torque_source", "Load", 860.0, 160.0, &[("torque", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 0.6, y1: -150.0 }))]);
    let oneway = b.add("freewheel", "OneWay", 520.0, 340.0, &[("mode", ch("Jamming"))]);
    b.con(engine, "out", pump, "shaft");
    b.con(engine, "stator", frame, "shaft");
    b.con(conv, "impeller", pump, "shaft");
    b.con(conv, "turbine", turbine, "shaft");
    b.con(load, "out", turbine, "shaft");
    b.con(oneway, "A", conv, "stator");
    b.con(oneway, "B", frame, "shaft");
    let s = &mut b.p.study;
    s.t_end = 12.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    s.solver = Some(LinearSolver::Apgd);
    b.p
}
