//! Gas force on the valve head against the valve spring: below the preload the valve stays on its seat with the net force
//! F_spring − Δp·A, above it the valve opens to the static deflection (Δp·A − F_0)/k and rings about it at the damped
//! natural frequency of the spring-mass system.
//!
//! Source: static equilibrium and the damped single-degree-of-freedom oscillator (Rao, Mechanical Vibrations, ch. 2):
//! ω_n = sqrt(k/m_eff), ζ = c/(2·sqrt(k·m_eff)), ω_d = ω_n·sqrt(1 − ζ²), and consecutive crossings of the equilibrium
//! position are π/ω_d apart. Valve: head diameter 36 mm (A = 1017.9 mm²), mass 85 g; linear spring F_0 = 340 N,
//! k = 52 N/mm, damping 25 N·s/m, mass 36 g of which one third moves with the valve (m_eff = 97 g). Valve tip clearance
//! 0.1 mm so the cam chain (on its base circle, 1 rpm for 0.2 s) never touches the valve. The gas force is the constant
//! pressure difference times the head area: Δp = 1.5 bar gives 152.7 N, Δp = 6 bar gives 610.7 N.
//! * Δp = 1.5 bar: seat force 340 − 152.7 = 187.3 N, valve closed (a run of the model: 187.30 N);
//! * Δp = 6 bar: equilibrium lift (610.7 − 340)/52 = 5.206 mm (run: 5.2063 mm), ω_n = 732 rad/s, ζ = 0.176, half
//!   period π/ω_d = 4.36 ms; successive crossings of the equilibrium lift are that far apart (run: overshoot 2.96 mm,
//!   0.570 of the step, which is ζ = 0.177).
//! Tolerances: static values 0.2 % (the settled state after 0.2 s of a 24 ms time constant); half period 1 % (linear
//! interpolation of the crossing times between 0.2 ms samples, and the 0.4 % uncertainty of the lumped mass).

use crate::common::*;

fn model(dp: f64) -> (Project, f64) {
    let area = std::f64::consts::FRAC_PI_4 * 0.036 * 0.036; // m²
    let mut b = B::new("gas force on the valve", "");
    let cam = b.add(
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
            ("rpm", f(FnSpec::Const { v: 1.0 })),
            ("angle0", n(300.0)),
        ],
    );
    let lifter = b.add(
        "vt_tappet",
        "Lifter",
        200.0,
        0.0,
        &[
            ("mass", n(75.0)),
            ("k_in", n(5e5)),
            ("zeta", n(0.05)),
            ("lash", n(0.0)),
            ("return_force", n(0.0)),
            ("face", ch("Roller")),
            ("r_roller", n(11.0)),
        ],
    );
    let valve = b.add(
        "vt_valve",
        "Valve",
        400.0,
        0.0,
        &[
            ("mass", n(85.0)),
            ("diameter", n(36.0)),
            ("k_tip", n(5e5)),
            ("zeta", n(0.05)),
            ("tip_lash", n(0.1)),
            ("k_seat", n(5e5)),
            ("seat_zeta", n(0.4)),
            ("gas_force", f(FnSpec::Const { v: dp * area })),
        ],
    );
    let spring = b.add(
        "vt_spring",
        "Spring",
        400.0,
        200.0,
        &[("preload", n(340.0)), ("rate", n(52.0)), ("damping", n(25.0)), ("mass", n(36.0))],
    );
    b.con(cam, "follower", lifter, "in");
    b.con(lifter, "out", valve, "in");
    b.con(spring, "valve", valve, "spring");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 1e-4;
    s.out_dt = 2e-4;
    (b.p, dp * area)
}

#[test]
fn gas_force_loads_the_seat_and_opens_the_valve_on_the_spring() {
    // below the preload: the valve rests on the seat with the net force
    let (p, f_gas) = model(1.5e5);
    let r = run(&p, 0);
    let seat = last(&r, "Valve", "seat force");
    assert!(rel(seat, 340.0 - f_gas) < 2e-3, "seat force {seat} N vs F_0 − Δp·A = {} N", 340.0 - f_gas);
    assert!(last(&r, "Valve", "lift").abs() < 0.01, "lift {} mm", last(&r, "Valve", "lift"));

    // above the preload: static deflection and ringing frequency
    let (p, f_gas) = model(6.0e5);
    let r = run(&p, 0);
    let (k, f0, c, m) = (52.0e3, 340.0, 25.0, 0.085 + 0.036 / 3.0);
    let x_eq = (f_gas - f0) / k * 1e3; // mm
    let lift = channel(&r, "Valve", "lift");
    let x_end = lift[lift.len() - 1];
    assert!(rel(x_end, x_eq) < 2e-3, "equilibrium lift {x_end} mm vs (Δp·A − F_0)/k = {x_eq} mm");
    assert!(
        rel(last(&r, "Spring", "force"), f_gas) < 2e-3,
        "spring force {} N vs gas force {f_gas} N",
        last(&r, "Spring", "force")
    );
    let (wn, zeta) = ((k / m).sqrt(), c / (2.0 * (k * m).sqrt()));
    let half_period = std::f64::consts::PI / (wn * (1.0 - zeta * zeta).sqrt());
    let mut cross = vec![];
    for i in 1..lift.len() {
        let (a, b) = (lift[i - 1] - x_eq, lift[i] - x_eq);
        if a * b < 0.0 {
            cross.push(r.time[i - 1] + (r.time[i] - r.time[i - 1]) * a / (a - b));
        }
    }
    assert!(cross.len() >= 6, "only {} crossings of the equilibrium lift", cross.len());
    let measured = (cross[5] - cross[0]) / 5.0;
    assert!(
        rel(measured, half_period) < 0.01,
        "half period {measured} s vs π/ω_d = {half_period} s (ω_n = {wn} rad/s, ζ = {zeta})"
    );
}
