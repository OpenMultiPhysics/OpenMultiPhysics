//! Bartz (1957) gas-side wall heat transfer and two-way `heat` interface on quasi-1D
//! `gas_rocket_nozzle` (`omp::gas::nozzle`):
//!
//! Chamber fed with hot gas (`p0 = 1.5 MPa`, `T0 = 2000 K`, frozen N2/O2 air mixture) through
//! a conical CD nozzle (`r_t = 15 mm`, `eps = 4.0`, `cr = 4.0`) to atmospheric back pressure.
//! Compares adiabatic baseline against a nozzle whose `heat` interface is coupled to a thermal mass
//! jacket (`th_mass` initially at `400 K` losing heat through `th_convection` to `300 K` coolant):
//! 1. Wiring `heat` activates Bartz wall heat transfer (`Bartz throat film coefficient > 0`) and
//!    heats the nozzle liner node (`T_wall(t_end) > T_wall(0)`).
//! 2. First-law thermal energy balance: cumulative liner energy gain + coolant heat loss equals
//!    integrated nozzle wall heat (`wall heat flow`, within 2%), and cooled nozzle exit static/stagnation
//!    temperature drops relative to the adiabatic nozzle.
//! 3. Steady Bartz wall heat metric (`Bartz total wall heat load`) matches transient Bartz wall heat.
//! 4. Step-halving convergence (`dt = 4e-5 -> 2e-5 -> 1e-5 s`) on wall liner temperature rise.

use crate::common::*;

fn build_nozzle_case(cooled: bool, dt: f64) -> Project {
    let mut b = B::new("Bartz nozzle regenerative cooling", "");
    b.add("gas_setup", "GasSetup", 0.0, 260.0, &[("species_out", Value::Text(String::new()))]);
    let inj = b.add(
        "gas_injector",
        "Feed",
        0.0,
        0.0,
        &[("species", Value::Text("N2:0.79, O2:0.21".into())), ("flow", f(FnSpec::Const { v: 1.4 })), ("T", n(2000.0))],
    );
    let cmb = b.add(
        "gas_volume",
        "Chamber",
        160.0,
        0.0,
        &[
            ("v", n(1.5e-3)),
            ("p0", n(1.5e6)),
            ("T0", n(2000.0)),
            ("comp", ch("Mole fractions")),
            ("x", Value::Text("N2:0.79, O2:0.21".into())),
        ],
    );
    let mut np = vec![
        ("geom_src", ch("Built-in bell or cone")),
        ("shape", ch("Conical (15° standard)")),
        ("r_t", n(0.015)),
        ("eps", n(4.0)),
        ("cr", n(4.0)),
        ("chem", ch("Frozen (chamber composition)")),
        ("ncells", i(60)),
        ("p0", n(1.5e6)),
        ("T0", n(2000.0)),
        ("comp", ch("Mole fractions")),
        ("x", Value::Text("N2:0.79, O2:0.21".into())),
        ("steady", Value::Bool(true)),
        ("kinetic", Value::Bool(false)),
    ];
    if cooled {
        np.push(("wall_heat", ch("Bartz (1957)")));
    }
    let noz = b.add("gas_rocket_nozzle", "Nozzle", 340.0, 0.0, &np);
    let amb = b.add(
        "gas_ambient",
        "Exhaust",
        520.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 1.0e5 })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(inj, "node", cmb, "a");
    b.con(cmb, "b", noz, "in");
    b.con(noz, "out", amb, "node");

    if cooled {
        let c_wall = 200.0;
        let wall = b.add("th_mass", "Liner", 340.0, 150.0, &[("c", n(c_wall)), ("T0", n(400.0))]);
        let conv = b.add(
            "th_convection",
            "CoolingJacket",
            420.0,
            180.0,
            &[("h", n(500.0)), ("area", n(0.05)), ("Tf", f(FnSpec::Const { v: 300.0 }))],
        );
        b.con(noz, "heat", wall, "node");
        b.con(conv, "surface", wall, "node");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 4.0e-3;
    s.dt = dt;
    s.out_dt = 2.0e-4;
    b.p
}

#[test]
fn gas_nozzle_bartz_regen_cooling_and_step_halving() {
    let r_adiab = run(&build_nozzle_case(false, 2e-5), 0);
    let r_cool_c = run(&build_nozzle_case(true, 4e-5), 0);
    let r_cool_m = run(&build_nozzle_case(true, 2e-5), 0);
    let r_cool_f = run(&build_nozzle_case(true, 1e-5), 0);

    let hg = last(&r_cool_f, "Nozzle", "Bartz throat film coefficient");
    assert!(hg > 500.0 && hg < 50_000.0, "unphysical Bartz throat film coefficient h_g = {hg} W/(m²·K)");

    // Note: wall heat flow on Nozzle is Q_wall > 0 from gas into wall/coolant
    let qw = channel(&r_cool_f, "Nozzle", "wall heat flow");
    let qw_last = *qw.last().unwrap();
    assert!(qw_last > 1e3, "expected substantial positive Bartz wall heat to coolant, got {qw_last} W");

    let t_liner = channel(&r_cool_f, "Liner", "temperature");
    let tw_end = *t_liner.last().unwrap();
    assert!(tw_end > 400.0 + 0.05, "coolant liner temperature failed to rise: {tw_end} K");
    close(last(&r_cool_f, "Nozzle", "wall temperature"), tw_end, 1.0, "nozzle wall T tracks thermal node");

    // Energy conservation on Liner mass: c * (T_end - T0) + coolant loss == integral(Q_wall dt)
    let t = &r_cool_f.time;
    let q_cool = channel(&r_cool_f, "CoolingJacket", "heat flow");
    let mut e_wall_in = 0.0_f64;
    let mut e_cool_out = 0.0_f64;
    for k in 1..t.len() {
        let dt_k = t[k] - t[k - 1];
        e_wall_in += 0.5 * (qw[k - 1] + qw[k]) * dt_k;
        e_cool_out += 0.5 * (q_cool[k - 1] + q_cool[k]) * dt_k;
    }
    let e_stored = 200.0 * (tw_end - 400.0);
    assert!(
        rel(e_stored + e_cool_out, e_wall_in) < 0.02,
        "thermal energy balance: stored {e_stored:.2} J + coolant {e_cool_out:.2} J vs Bartz Q_in {e_wall_in:.2} J"
    );

    // Gas exit stagnation enthalpy drops relative to adiabatic baseline
    let te_adiab = last(&r_adiab, "Nozzle", "exit temperature");
    let te_cool = last(&r_cool_f, "Nozzle", "exit temperature");
    assert!(te_cool < te_adiab - 0.5, "cooled exit temperature {te_cool:.2} K not below adiabatic {te_adiab:.2} K");

    // Steady metric check
    let q_steady = r_cool_f
        .metrics
        .iter()
        .find(|m| m.0.starts_with("Nozzle") && m.1 == "Bartz total wall heat load")
        .map(|m| m.2)
        .expect("missing steady Bartz total wall heat load metric");
    assert!(q_steady > 1e3 && rel(q_steady, qw_last) < 0.35, "steady Bartz {q_steady} vs transient {qw_last}");

    // Step halving on Liner temperature rise
    let dt_c = *channel(&r_cool_c, "Liner", "temperature").last().unwrap() - 400.0;
    let dt_m = *channel(&r_cool_m, "Liner", "temperature").last().unwrap() - 400.0;
    let dt_f = tw_end - 400.0;
    assert!(
        (dt_m - dt_f).abs() < (dt_c - dt_m).abs(),
        "step halving did not converge Liner dT: c={dt_c:.4}, m={dt_m:.4}, f={dt_f:.4}"
    );
}
