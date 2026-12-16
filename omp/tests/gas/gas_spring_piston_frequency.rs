//! Gas spring: a closed adiabatic engine cylinder (valves shut, no combustion) whose 'piston' interface drives a free
//! Chrono body of mass m on a prismatic joint. The trapped gas is an adiabatic spring of stiffness γ·p·A²/V, so the
//! piston oscillates at ω = √(γ·p·A²/(m·V)) about the equilibrium where the gas pressure equals the crankcase
//! pressure (gas → mechanics through the piston force, mechanics → gas through the volume).

use crate::common::*;

#[test]
fn gas_spring_frequency() {
    let (bore, stroke, cr, mass) = (0.1, 0.1, 2.0, 1.0);
    let (p_cc, p0) = (101325.0, 102000.0);
    let mut b = B::new("gas spring", "");
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        0.0,
        0.0,
        &[
            ("bore", n(bore)),
            ("stroke", n(stroke)),
            ("rod", n(0.2)),
            ("cr", n(cr)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("theta0", n(180.0)),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("p_cc", n(p_cc)),
            ("p0", n(p0)),
            ("T0", n(300.0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let piston = b.add(
        "body",
        "Piston",
        200.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(mass)), ("pos", v3(0.0, 0.0, 0.0))],
    );
    b.set_geom(piston, box_asset("Piston", [0.0; 3], [0.05, 0.05, 0.05], [0.0; 3]));
    let gnd = b.add("ground", "Ground", 400.0, 0.0, &[]);
    let guide = b.add("prismatic", "Guide", 300.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    b.con(cyl, "piston", piston, "frame");
    b.con(guide, "A", piston, "frame");
    b.con(guide, "B", gnd, "frame");
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.6;
    s.dt = 5e-5;
    s.out_dt = 2e-4;
    let r = run(&b.p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let gamma = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap()).gamma(300.0);
    let area = 0.25 * std::f64::consts::PI * bore * bore;
    let v0 = area * stroke * cr / (cr - 1.0);
    // equilibrium volume: adiabatic expansion from p0 to the crankcase pressure
    let v_eq = v0 * (p0 / p_cc).powf(1.0 / gamma);
    let w = (gamma * p_cc * area * area / (mass * v_eq)).sqrt();
    let pc = channel(&r, "Cylinder", "pressure");
    let amp = pc.iter().cloned().fold(f64::MIN, f64::max) - pc.iter().cloned().fold(f64::MAX, f64::min);
    assert!(amp > 500.0, "the piston does not oscillate (pressure swing {amp} Pa)");
    let t = period(&r.time, &pc, 0.0);
    let wn = 2.0 * std::f64::consts::PI / t;
    assert!(rel(wn, w) < 0.02, "ω = {wn} rad/s vs √(γpA²/(mV)) = {w} rad/s");
}
