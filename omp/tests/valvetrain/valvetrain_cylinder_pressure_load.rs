//! Coupled cylinder-to-port gas pressure load on a poppet valve (`vt_valve` ↔ `gas_cylinder`, J3).
//!
//! An inward-opening poppet valve (`d_head = 36 mm`, `A_head = (π/4)·d_head² = 1.0179×10⁻³ m²`)
//! is wired via its `lift` interface to the `exhaust_valve` interface of a stationary-piston
//! adiabatic `gas_cylinder` held at prescribed pressure `p_cyl = 5.0 bar` against an exhaust port
//! ambient at `p_port = 1.0 bar` (`Δp = 4.0 bar`, `F_gas = (p_cyl − p_port)·A_head = 407.15 N`
//! opposing valve opening). A tiny discharge coefficient (`ev_cd = 1e-5`) and large cylinder volume
//! keep `p_cyl` constant to `< 0.01 %` while the cam opens the valve slowly (`60 rpm`, peak lift
//! `x ≈ 6.5 mm`, linear spring `F_0 = 200 N`, `k = 40 N/mm`).
//!
//! Verified against closed-form static equilibrium and virtual-work identities:
//! 1. With `gas_pressure_load = true` (default):
//!    - Channel `Valve:gas pressure load` equals `(p_cyl − p_port)·A_head = 407.15 N`.
//!    - On the base circle (`lift = 0`), seat force equals `F_0 + F_gas = 607.15 N`.
//!    - At peak lift `x`, valve tip drive force equals `F_0 + k·x + F_gas`.
//!    - Camshaft work to peak lift `∫ T_cam·ω dt` equals spring energy plus gas opening work:
//!      `W_cam = F_0·x + ½·k·x² + F_gas·x`.
//! 2. With `gas_pressure_load = false` (explicit off switch):
//!    - Channel `Valve:gas pressure load` is `0 N`.
//!    - Base-circle seat force equals `F_0 = 200 N`, peak tip force equals `F_0 + k·x`, and
//!      camshaft opening work equals spring energy `F_0·x + ½·k·x²` only.
//!    - Difference `W_cam(on) − W_cam(off)` equals `F_gas·x`.
//! 3. Additive superposition with user-prescribed `gas_force` (`+100 N` opening assist):
//!    - Net closing load reduces to `F_gas − 100 N`, and camshaft opening work equals
//!      `F_0·x + ½·k·x² + (F_gas − 100 N)·x`.

use crate::common::*;
use std::f64::consts::{FRAC_PI_4, PI};

const D_HEAD_MM: f64 = 36.0;
const P_CYL: f64 = 5.0e5;
const P_PORT: f64 = 1.0e5;
const F0_SPRING: f64 = 200.0;
const K_SPRING: f64 = 40.0e3; // N/m (40 N/mm)

fn build_model(gas_pressure_load: bool, user_gas_force: f64) -> Project {
    let k_contact = 5.0e5; // N/mm
    let mut bld = B::new("Poppet valve cylinder gas pressure load", "");

    let cam = bld.add(
        "vt_cam",
        "Cam",
        0.0,
        0.0,
        &[
            ("profile", ch("Polydyne (high speed)")),
            ("lift", n(6.5)),
            ("nose", n(180.0)),
            ("dur_open", n(62.0)),
            ("dur_close", n(62.0)),
            ("ramp_h", n(0.20)),
            ("ramp_dur", n(18.0)),
            ("nose_k", n(4.0)),
            ("base_r", n(18.0)),
            ("speed_drive", ch("Speed function")),
            ("rpm", f(FnSpec::Const { v: 60.0 })),
            ("angle0", n(90.0)),
        ],
    );
    let lifter = bld.add(
        "vt_tappet",
        "Lifter",
        180.0,
        0.0,
        &[
            ("mass", n(70.0)),
            ("k_in", n(k_contact)),
            ("zeta", n(0.05)),
            ("lash", n(0.0)),
            ("return_force", n(0.0)),
            ("face", ch("Roller")),
            ("r_roller", n(11.0)),
        ],
    );
    let valve = bld.add(
        "vt_valve",
        "Valve",
        360.0,
        0.0,
        &[
            ("mass", n(85.0)),
            ("diameter", n(D_HEAD_MM)),
            ("k_tip", n(k_contact)),
            ("zeta", n(0.05)),
            ("tip_lash", n(0.05)),
            ("k_seat", n(k_contact)),
            ("seat_zeta", n(0.4)),
            ("gas_pressure_load", b(gas_pressure_load)),
            ("gas_force", f(FnSpec::Const { v: user_gas_force })),
        ],
    );
    let spring = bld.add(
        "vt_spring",
        "Spring",
        360.0,
        180.0,
        &[("preload", n(F0_SPRING)), ("rate", n(K_SPRING * 1e-3)), ("damping", n(1.0)), ("mass", n(30.0))],
    );

    let intake_amb = bld.add(
        "gas_ambient",
        "IntakePort",
        560.0,
        -120.0,
        &[("p", f(FnSpec::Const { v: P_PORT })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let exhaust_amb = bld.add(
        "gas_ambient",
        "ExhaustPort",
        760.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_PORT })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let cyl = bld.add(
        "gas_cylinder",
        "Cylinder",
        560.0,
        0.0,
        &[
            ("bore", n(0.30)),
            ("stroke", n(0.30)),
            ("rod", n(0.60)),
            ("cr", n(2.0)),
            ("rpm", n(0.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("p0", n(P_CYL)),
            ("T0", n(300.0)),
            ("iv_lift", n(0.0)),
            ("iv_cd", n(1.0e-5)),
            ("ev_cd", n(1.0e-5)),
        ],
    );
    bld.add("gas_setup", "GasSetup", 560.0, 180.0, &[("species_out", Value::Text(String::new()))]);

    bld.con(cam, "follower", lifter, "in");
    bld.con(lifter, "out", valve, "in");
    bld.con(spring, "valve", valve, "spring");
    bld.con(valve, "lift", cyl, "exhaust_valve");
    bld.con(intake_amb, "node", cyl, "intake");
    bld.con(cyl, "exhaust", exhaust_amb, "node");

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.30;
    s.dt = 1.0e-4;
    s.out_dt = 1.0e-3;
    bld.p
}

fn opening_metrics(r: &CaseResult) -> (f64, f64, f64, f64, f64) {
    let lift = channel(r, "Valve", "lift");
    let seat = channel(r, "Valve", "seat force");
    let tip = channel(r, "Valve", "drive force at the tip");
    let gload = channel(r, "Valve", "gas pressure load");
    let tq = channel(r, "Cam", "load torque on the shaft");
    let rpm = channel(r, "Cam", "speed");

    // Settled base-circle sample before the cam ramp starts (cam angle ~93 deg, t = 0.01 s).
    let i_base = r.time.iter().position(|&t| t >= 0.01 - 1e-9).expect("base circle sample");
    let i_pk = (0..lift.len()).max_by(|&a, &b| lift[a].partial_cmp(&lift[b]).unwrap()).unwrap();
    let x_pk = lift[i_pk] * 1e-3;
    assert!(x_pk > 6.0e-3, "expected peak lift > 6 mm, got {:.3} mm", lift[i_pk]);

    let mut work = 0.0;
    for k in 0..i_pk {
        let p0 = tq[k] * rpm[k] * PI / 30.0;
        let p1 = tq[k + 1] * rpm[k + 1] * PI / 30.0;
        work += 0.5 * (p0 + p1) * (r.time[k + 1] - r.time[k]);
    }
    (x_pk, seat[i_base], tip[i_pk], gload[i_pk], work)
}

#[test]
fn cylinder_pressure_loads_poppet_valve_and_camshaft_work_with_off_switch() {
    let a_head = FRAC_PI_4 * (D_HEAD_MM * 1e-3).powi(2);
    let f_gas_exact = (P_CYL - P_PORT) * a_head; // 407.1504 N

    // 1. Coupled gas pressure load enabled (default).
    let r_on = run(&build_model(true, 0.0), 0);
    let (x_on, seat_on, tip_on, gload_on, work_on) = opening_metrics(&r_on);
    assert_rel_close(gload_on, f_gas_exact, 2e-3, "Valve gas pressure load (on)");
    assert_rel_close(seat_on, F0_SPRING + f_gas_exact, 5e-3, "base-circle seat force (on)");
    assert_rel_close(tip_on, F0_SPRING + K_SPRING * x_on + f_gas_exact, 1e-2, "peak tip drive force (on)");
    let e_spring_on = F0_SPRING * x_on + 0.5 * K_SPRING * x_on * x_on;
    let w_gas_exact = f_gas_exact * x_on;
    assert_rel_close(work_on, e_spring_on + w_gas_exact, 1.5e-2, "camshaft opening work (spring + gas)");

    // 2. Explicit off switch (`gas_pressure_load = false`) zeroes coupled gas pressure load.
    let r_off = run(&build_model(false, 0.0), 0);
    let (x_off, seat_off, tip_off, gload_off, work_off) = opening_metrics(&r_off);
    close(gload_off, 0.0, 1e-12, "Valve gas pressure load (off)");
    assert_rel_close(seat_off, F0_SPRING, 5e-3, "base-circle seat force (off)");
    assert_rel_close(tip_off, F0_SPRING + K_SPRING * x_off, 1e-2, "peak tip drive force (off)");
    let e_spring_off = F0_SPRING * x_off + 0.5 * K_SPRING * x_off * x_off;
    assert_rel_close(work_off, e_spring_off, 1.5e-2, "camshaft opening work (off: spring only)");
    assert_rel_close(work_on - work_off, w_gas_exact, 2e-2, "extra camshaft opening work from cylinder pressure");

    // 3. Coupled gas pressure load adds cleanly to a user-prescribed `gas_force` function.
    let f_user = 100.0; // +100 N in opening direction
    let r_add = run(&build_model(true, f_user), 0);
    let (x_add, seat_add, tip_add, gload_add, work_add) = opening_metrics(&r_add);
    assert_rel_close(gload_add, f_gas_exact, 2e-3, "coupled gas pressure load channel unchanged by user gas_force");
    assert_rel_close(seat_add, F0_SPRING + f_gas_exact - f_user, 5e-3, "base-circle seat force (coupled + user)");
    assert_rel_close(tip_add, F0_SPRING + K_SPRING * x_add + f_gas_exact - f_user, 1e-2, "peak tip force (coupled + user)");
    let e_spring_add = F0_SPRING * x_add + 0.5 * K_SPRING * x_add * x_add;
    assert_rel_close(
        work_add,
        e_spring_add + (f_gas_exact - f_user) * x_add,
        1.5e-2,
        "camshaft opening work (coupled + user gas_force)",
    );
}
