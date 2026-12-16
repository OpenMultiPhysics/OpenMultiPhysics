//! Gas valve: opening fraction over the crank angle of a Chrono shaft (cam profile) and the one-way (check) option.
//!
//! Cam valve: a 30 mm port (C_d = 0.65) between a 3 bar reservoir and 1 atm (expansion ratio 2.96 > 1.893, so the flow
//! is choked and proportional to the open area: ṁ = f(θ)·C_d·A·p0/√(R·T0)·√γ·(2/(γ+1))^((γ+1)/(2(γ−1))), Anderson,
//! Modern Compressible Flow, choked mass flow). The cam wire 'crank' goes to a Chrono shaft that a speed motor drives at
//! 2000 rpm; the opening table is a triangle, 0 below −60°, 1 at 0°, 0 above 60° of a 720° (four-stroke) cycle, so the
//! flow must follow f(θ) with θ the shaft angle wrapped into [−360°, 360°) (net.rs: (θ + period/2) mod period − period/2)
//! and must be exactly zero outside ±60°. Two cycles are run (0.12 s) at 0.1 ms output steps. Tolerance 3 % of the
//! full-open flow: the flow channel is the value of the last rate evaluation of a step, taken at an angle within the
//! step (1.2° per 0.1 ms at 2000 rpm, 2 % of the 60° ramp, so up to 2 % of the full flow on the ramps), and the solver
//! evaluates γ at the stagnation state; the observed deviation is 1.2 %.
//!
//! Check valve (one-way a -> b): the pressurised side is wired to b and the low side to a, so the flow a -> b is
//! blocked: the check valve passes zero flow, whereas the same valve without the check option passes the full
//! choked flow in reverse, −ṁ_full. Tolerance 0.3 % on the reverse flow (reference γ at 300 K).

use crate::common::*;

const P_HI: f64 = 3.0e5;
const P_LO: f64 = 101325.0;
const T0: f64 = 300.0;
const D: f64 = 0.03;
const CD: f64 = 0.65;
const RPM: f64 = 2000.0;

fn full_open_flow() -> f64 {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let g = mix.gamma(T0);
    CD * 0.25 * std::f64::consts::PI * D * D * P_HI / (mix.r * T0).sqrt()
        * g.sqrt()
        * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)))
}

fn cam_model() -> Project {
    let w = RPM * std::f64::consts::PI / 30.0;
    let mut b = B::new("cam valve", "");
    let sup = b.add(
        "gas_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_HI })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    let cam = FnSpec::Table { pts: vec![[-360.0, 0.0], [-60.0, 0.0], [0.0, 1.0], [60.0, 0.0], [360.0, 0.0]] };
    let v = b.add(
        "gas_valve",
        "Valve",
        200.0,
        0.0,
        &[
            ("d", n(D)),
            ("cd", n(CD)),
            ("control", ch("Crank angle (cycle, crank interface)")),
            ("cam", f(cam)),
            ("period", n(720.0)),
        ],
    );
    let sink = b.add(
        "gas_ambient",
        "Sink",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_LO })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    let shaft = b.add("shaft", "Cam", 200.0, 150.0, &[("inertia", n(1e-2)), ("speed0", n(w))]);
    let drive = b.add("motor_speed", "Drive", 200.0, 300.0, &[("speed", f(FnSpec::Const { v: w }))]);
    b.con(sup, "node", v, "a");
    b.con(v, "b", sink, "node");
    b.con(v, "crank", shaft, "shaft");
    b.con(drive, "out", shaft, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.12;
    s.dt = 1e-4;
    s.out_dt = 1e-4;
    b.p
}

fn check_model(check: bool) -> Project {
    let mut b = B::new("check valve", "");
    let lo = b.add(
        "gas_ambient",
        "Low",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_LO })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    let v = b.add(
        "gas_valve",
        "Valve",
        200.0,
        0.0,
        &[
            ("d", n(D)),
            ("cd", n(CD)),
            ("control", ch("Time function")),
            ("f", f(FnSpec::Const { v: 1.0 })),
            ("check", Value::Bool(check)),
        ],
    );
    let hi = b.add(
        "gas_ambient",
        "High",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_HI })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    b.con(lo, "node", v, "a");
    b.con(v, "b", hi, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.02;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    b.p
}

#[test]
fn cam_valve_follows_the_profile_and_check_valve_blocks_reverse_flow() {
    let m_full = full_open_flow();
    let r = run(&cam_model(), 0);
    let ang = channel(&r, "Cam", "angle");
    let md = channel(&r, "Valve", "mass flow");
    assert!(ang.len() > 1000 && ang.len() == md.len(), "{} samples", ang.len());
    // the shaft is driven at 2000 rpm: two 720° cycles in 0.12 s
    let turned = ang[ang.len() - 1].to_degrees();
    assert!(rel(turned, 360.0 * RPM / 60.0 * 0.12) < 1e-3, "shaft turned {turned}°");
    let (mut worst, mut n_open, mut n_closed) = (0.0f64, 0, 0);
    // sample 0 is the state before the first step
    for k in 1..md.len() {
        let th = (ang[k].to_degrees() + 360.0).rem_euclid(720.0) - 360.0;
        let fr = (1.0 - th.abs() / 60.0).max(0.0);
        worst = worst.max((md[k] - fr * m_full).abs() / m_full);
        if th.abs() > 65.0 {
            n_closed += 1;
            assert!(md[k].abs() < 1e-9, "valve closed at {th}° but ṁ = {} kg/s", md[k]);
        } else if th.abs() < 30.0 {
            n_open += 1;
            assert!(md[k] > 0.4 * m_full, "valve open at {th}° but ṁ = {} kg/s (full open {m_full} kg/s)", md[k]);
        }
    }
    assert!(n_open >= 90 && n_closed > 500, "samples in the open/closed windows: {n_open}/{n_closed}");
    assert!(
        worst < 0.03,
        "flow deviates from f(θ)·ṁ_full by {:.2} % of the full-open flow {m_full} kg/s",
        100.0 * worst
    );
    let peak = md.iter().cloned().fold(f64::MIN, f64::max);
    assert!(rel(peak, m_full) < 0.03, "peak flow {peak} kg/s vs {m_full} kg/s");

    // one-way valve: no flow against the check direction, full flow in reverse without it
    let blocked = last(&run(&check_model(true), 0), "Valve", "mass flow");
    assert!(blocked.abs() < 1e-9, "check valve passes {blocked} kg/s against its direction");
    let reverse = last(&run(&check_model(false), 0), "Valve", "mass flow");
    assert!(
        reverse < 0.0 && rel(-reverse, m_full) < 3e-3,
        "reverse flow of the plain valve {reverse} kg/s vs {} kg/s",
        -m_full
    );
}
