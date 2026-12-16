//! Reactor Time History 'gas' interface: a reactor wired to a gas reservoir always takes its initial temperature
//! and pressure from that reservoir, overriding default or hardcoded T0 / p0 attributes on the reactor.
//!
//! The reactor is a closed, adiabatic constant-volume vessel of air (the h2o2 mechanism has no reaction between O2 and N2
//! at these temperatures, so the composition is frozen); the reservoir is a gas Ambient at 650 K and 3 bar. Even though
//! the reactor retains library-default (or explicitly different) T0 / p0 attributes, the wired reservoir takes precedence:
//! * the reactor starts at T = 650 K and p = 3·10⁵ Pa (10⁻⁹ and 10⁻⁶ relative);
//! * its density is the ideal-gas density of air at that state, ρ = p / (R·T) with R of the O2:1, N2:3.76 mixture (10⁻⁶);
//! * nothing reacts and no heat leaves, so T and p stay constant (10⁻⁴ relative over 1 ms).
//!
//! Skipped without Cantera.

use crate::common::*;

const T_RES: f64 = 650.0;
const P_RES: f64 = 3.0e5;

#[test]
fn reactor_takes_its_initial_state_from_the_wired_gas_reservoir() {
    if !crate::require_cantera() {
        return;
    }
    let mut b = B::new("reactor gas interface", "");
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)"))]);
    let feed = b.add(
        "gas_ambient",
        "Feed",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: P_RES })), ("T", f(FnSpec::Const { v: T_RES }))],
    );
    let r = b.add(
        "chem_reactor",
        "Reactor",
        200.0,
        0.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("comp", ch("Air (oxidizer)")),
            ("reactor", ch("Constant volume (adiabatic)")),
            ("species", Value::Text("O2, N2".into())),
            ("v", n(1e-3)),
        ],
    );
    b.con(feed, "node", r, "gas");
    // T0 and p0 remain populated with library defaults on chem_reactor; the wired gas reservoir
    // must take precedence without removing T0 / p0 attributes.
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 1e-3;
    s.dt = 1e-5;
    s.out_dt = 1e-4;
    let res = run(&b.p, 0);
    let (t, p, rho) = (channel(&res, "Reactor", "T"), channel(&res, "Reactor", "p"), channel(&res, "Reactor", "rho"));
    let mech = omp::gas::thermo::load("h2o2.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    assert!(rel(t[0], T_RES) < 1e-9, "initial T = {} K vs reservoir {T_RES} K", t[0]);
    assert!(rel(p[0], P_RES) < 1e-6, "initial p = {} Pa vs reservoir {P_RES} Pa", p[0]);
    assert!(
        rel(rho[0], P_RES / (air.r * T_RES)) < 1e-6,
        "density {} kg/m³ vs p / (R T) = {}",
        rho[0],
        P_RES / (air.r * T_RES)
    );
    for k in 0..t.len() {
        assert!(
            rel(t[k], T_RES) < 1e-4 && rel(p[k], P_RES) < 1e-4,
            "t = {}: T = {} K, p = {} Pa drift of the frozen, adiabatic vessel",
            res.time[k],
            t[k],
            p[k]
        );
    }
}
