//! Gas-dynamics component options that the other gas tests exercise only through library constants or not
//! at all: initial-composition modes, chemistry models, friction and wall heat of the reactive duct, and the
//! finite-volume rocket nozzle's model, domain, chemistry and contact options.
//!
//! References:
//! * Composition modes: an explicit mole or mass fraction text that spells out the same mixture as the
//!   fuel-air mode (stoichiometric H2/air: mole ratio H2:O2:N2 = 1:0.5:1.88) is the same initial state, so the
//!   one-step ignition of the closed pipe, duct and combustor from 1200 K / 1 atm gives the same temperature
//!   and pressure (0.2 %, the normalisation of the text); the burned mixture (complete-combustion products at the
//!   same temperature) contains no fuel and stays at 1200 K (no heat release; 2 K).
//! * Cylinder and rotor compression: reversible adiabatic compression of an ideal gas of variable heat capacity,
//!   the integral of c_v / T dT from T0 to T2 equals R ln(CR) (the NASA-polynomial c_p of the mixture is integrated
//!   independently of the model); p2 = p0 CR T2 / T0.
//! * Flow-through composition: a reservoir of mass fractions Y feeds a stirred volume; after many residence times
//!   the volume holds the reservoir composition, X_i = (Y_i / W_i) / sum(Y_j / W_j).
//! * Constant Darcy factor: low-speed duct flow driven by dp between two reservoirs obeys
//!   dp = (f L / D + 1) rho u^2 / 2 (friction plus the exit velocity head; Mach below 0.1).
//! * Dittus-Boelter wall heat: constant wall temperature, T_out = T_w - (T_w - T_in) exp(-NTU), NTU = h pi D L /
//!   (m cp), Nu = 0.023 Re^0.8 Pr^0.4 (Incropera and DeWitt).
//! * One-step and equilibrium chemistry in a closed volume: constant-volume combustion of stoichiometric H2/air
//!   from 1200 K reaches the complete-combustion UV temperature with the one-step model and the lower (dissociated)
//!   UV-equilibrium temperature with the equilibrium model.
//! * Rocket nozzle options: a 3D grid without asymmetry reproduces the 2D axisymmetric thrust coefficient and
//!   carries no side force; an external cross flow loads the nozzle sideways; native finite-rate kinetics equal
//!   the stiff constant-volume reactor; the double-flux contact treatment leaves the integral thrust unchanged.

use crate::common::*;
use omp::gas::cantera::Gas;
use omp::gas::thermo;
use omp::model::SteppingMode;

const MECH_H2: &str = "h2o2.yaml (hydrogen–oxygen: 10 species)";
const W_H2: f64 = 2.01588;
const W_O2: f64 = 31.998;
const W_N2: f64 = 28.0134;

/// Text of the stoichiometric H2/air mixture: mole fractions and mass fractions.
fn h2_air_x(comp: &str) -> String {
    if comp == "Mass fractions" {
        let (a, b, c) = (W_H2, 0.5 * W_O2, 1.88 * W_N2);
        let s = a + b + c;
        format!("H2:{:.8}, O2:{:.8}, N2:{:.8}", a / s, b / s, c / s)
    } else {
        "H2:1, O2:0.5, N2:1.88".to_string()
    }
}

/// Closed adiabatic reactor of stoichiometric H2/air at 1200 K, 1 atm, with composition `comp` and chemistry `chem`.
fn closed_reactor(kind: &str, comp: &str, chem: &str) -> CaseResult {
    let mut bld = B::new("closed_reactor", "");
    bld.add("gas_setup", "GasSetup", 100.0, 240.0, &[("mech", ch(MECH_H2)), ("species_out", Value::Text(String::new()))]);
    let mut attrs: Vec<(&str, Value)> = vec![
        ("p0", n(101_325.0)),
        ("T0", n(1200.0)),
        ("comp", ch(comp)),
        ("fuel", Value::Text("H2".into())),
        ("phi", n(1.0)),
        ("chem", ch(chem)),
    ];
    if comp == "Mole fractions" || comp == "Mass fractions" {
        attrs.push(("x", Value::Text(h2_air_x(comp))));
    }
    let dt = match kind {
        "gas_pipe" => {
            attrs.extend([
                ("length", n(0.20)),
                ("d_a", n(0.04)),
                ("d_b", n(0.04)),
                ("ncells", i(8)),
                ("friction", ch("Frictionless")),
                ("u0", n(0.0)),
            ]);
            5.0e-5
        }
        "gas_duct" => {
            attrs.extend([
                ("length", n(0.20)),
                ("area", n(2.0e-4)),
                ("ncells", i(10)),
                ("inj_area", n(0.0)),
                ("exit_area", n(0.0)),
                ("ignite", b(false)),
                ("u0", n(0.0)),
            ]);
            5.0e-5
        }
        "gas_combustor" => {
            attrs.extend([("v", n(1.0e-3)), ("fuel_in", Value::Text("H2".into())), ("fuel_flow", f(FnSpec::Const { v: 0.0 })), ("ignite", n(0.0))]);
            2.5e-5
        }
        _ => {
            attrs.push(("v", n(1.0e-3)));
            2.5e-5
        }
    };
    bld.add(kind, "Reactor", 100.0, 100.0, &attrs);
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0e-3;
    p.study.dt = dt;
    p.study.out_dt = 2.0e-4;
    run(&p, 0)
}

/// (temperature, pressure) at the end of a closed-reactor run.
fn closed_state(r: &CaseResult, kind: &str) -> (f64, f64) {
    if kind == "gas_pipe" || kind == "gas_duct" {
        (last(r, "Reactor", "temperature a"), last(r, "Reactor", "pressure a"))
    } else {
        (last(r, "Reactor", "temperature"), last(r, "Reactor", "pressure"))
    }
}

/// One row of the composition-mode check: the one-step closed reactor of `kind` with composition `opt` against the
/// stoichiometric fuel-air reference of the same component.
fn check_composition_mode(kind: &str, opt: &str) {
    let chem = "Global one-step (Westbrook–Dryer)";
    let (t_ref, p_ref) = closed_state(&closed_reactor(kind, "Fuel–air mixture", chem), kind);
    let (t, p) = closed_state(&closed_reactor(kind, opt, chem), kind);
    crate::common::measure(&format!("closed_reactor_t_{kind}_{}", opt.replace([' ', '–'], "_")), t, t_ref);
    assert!(t_ref > 2400.0, "{kind}: the fuel-air reference must ignite, T = {t_ref:.1} K");
    if opt == "Burned fuel–air mixture" {
        assert!((t - 1200.0).abs() < 2.0, "{kind} burned: T = {t:.2} K must stay at 1200 K");
        assert!(rel(p, 101_325.0) < 2e-3, "{kind} burned: p = {p:.0} Pa must stay at 1 atm");
    } else {
        // The mass-fraction text carries 8 digits, which moves the ignited temperature by 1.9e-5 (observed); the
        // tolerance is about five times that.
        assert!(rel(t, t_ref) < 1e-4, "{kind} {opt}: T = {t:.1} K vs fuel-air {t_ref:.1} K");
        assert!(rel(p, p_ref) < 1e-4, "{kind} {opt}: p = {p:.0} Pa vs fuel-air {p_ref:.0} Pa");
    }
}

#[test]
fn closed_reactor_composition_modes_describe_the_same_or_the_burned_mixture() {
    // The one-step model ignites the fuel-air mixture; the same mixture given as explicit mole or mass
    // fractions ignites identically; the burned mixture has no fuel and does not react.
    for (kind, key, opt) in [
        ("gas_combustor", "comp", "Burned fuel–air mixture"),
        ("gas_combustor", "comp", "Mass fractions"),
        ("gas_duct", "comp", "Mass fractions"),
        ("gas_duct", "comp", "Mole fractions"),
        ("gas_pipe", "comp", "Mass fractions"),
        ("gas_pipe", "comp", "Mole fractions"),
    ] {
        assert_eq!(key, "comp");
        check_composition_mode(kind, opt);
    }
}

#[test]
fn closed_reactor_fuel_air_mixture_composition_burns_to_the_complete_combustion_state() {
    if !crate::require_cantera() {
        return;
    }
    // Stoichiometric H2-air at 1200 K and 1 atm in a closed volume: the one-step model burns it completely, so the end
    // state is the complete-combustion state at the initial internal energy (constant-volume, adiabatic): 3698 K.
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml");
    let y_u = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoich H2/air");
    let y_c = mech.complete_combustion(&y_u).expect("complete combustion");
    let t_complete = mech.mix(&y_c).t_from_e(mech.mix(&y_u).e(1200.0), 3500.0);
    for (kind, key, opt) in [
        ("gas_combustor", "comp", "Fuel–air mixture"),
        ("gas_duct", "comp", "Fuel–air mixture"),
        ("gas_pipe", "comp", "Fuel–air mixture"),
    ] {
        assert_eq!(key, "comp");
        let (t, p) = closed_state(&closed_reactor(kind, opt, "Global one-step (Westbrook–Dryer)"), kind);
        crate::common::measure(&format!("closed_reactor_fuel_air_t_{kind}"), t, t_complete);
        // 1e-6: the end state is reached well within 1 ms (below 1e-9 observed for the duct and the pipe)
        assert!(rel(t, t_complete) < 1e-6, "{kind} {opt}: T = {t:.3} K vs complete combustion {t_complete:.3} K");
        assert!(p > 2.0e5, "{kind} {opt}: constant-volume pressure rise too small, p = {p:.0} Pa");
    }
}

#[test]
fn closed_duct_burned_composition_stays_at_the_initial_state() {
    // The burned mixture of H2/air contains no H2, so the species set that the Gas Setup keeps for the component
    // does not contain the fuel named in its `fuel` attribute; the burned mode must still resolve.
    for (kind, key, opt) in [("gas_duct", "comp", "Burned fuel–air mixture")] {
        assert_eq!(key, "comp");
        check_composition_mode(kind, opt);
    }
}

#[test]
fn closed_reactor_one_step_calibrated_and_detailed_chemistry_ignite() {
    if !crate::require_cantera() {
        return;
    }
    // End state after 1 ms from 1200 K: detailed kinetics reach the constant-volume (UV) equilibrium, the one-step
    // models the complete-combustion state (the same references as the volume test).
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml");
    let y_u = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoich H2/air");
    let y_c = mech.complete_combustion(&y_u).expect("complete combustion");
    let t_complete = mech.mix(&y_c).t_from_e(mech.mix(&y_u).e(1200.0), 3500.0);
    let gas = Gas::new("h2o2.yaml", "").expect("Cantera h2o2.yaml");
    let rho0 = gas.props(1200.0, 101_325.0, &y_u).expect("density").rho;
    let (t_eq, _) = gas.equilibrate("UV", 1200.0, rho0, &y_u).expect("UV equilibrium");
    for (kind, key, opt) in [
        ("gas_duct", "chem", "Detailed kinetics (Cantera)"),
        ("gas_duct", "chem", "Global one-step (Westbrook–Dryer)"),
        ("gas_pipe", "chem", "Detailed kinetics (Cantera)"),
        ("gas_pipe", "chem", "Global one-step (Westbrook–Dryer)"),
        ("gas_pipe", "chem", "Global one-step (calibrated to Cantera ignition delay)"),
    ] {
        assert_eq!(key, "chem");
        let r = closed_reactor(kind, "Fuel–air mixture", opt);
        let (t, p) = closed_state(&r, kind);
        let t_ref = if opt.starts_with("Detailed") { t_eq } else { t_complete };
        crate::common::measure(&format!("closed_reactor_chem_t_{kind}_{}", opt.len()), t, t_ref);
        assert!(p > 2.0e5, "{kind} {opt}: pressure rise too small, p = {p:.0} Pa");
        // 1e-6: the end states are reached well within 1 ms; observed 5e-9 (detailed) and below 1e-9 (one-step).
        assert!(rel(t, t_ref) < 1e-6, "{kind} {opt}: T = {t:.3} K vs reference {t_ref:.3} K");
    }
}

#[test]
fn volume_one_step_and_equilibrium_chemistry_reach_their_constant_volume_states() {
    if !crate::require_cantera() {
        return;
    }
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml");
    let y_u = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("stoich H2/air");
    let y_c = mech.complete_combustion(&y_u).expect("complete combustion");
    let e_u = mech.mix(&y_u).e(1200.0);
    let t_complete = mech.mix(&y_c).t_from_e(e_u, 3500.0);
    let gas = Gas::new("h2o2.yaml", "").expect("Cantera h2o2.yaml");
    let rho0 = gas.props(1200.0, 101_325.0, &y_u).expect("density").rho;
    let (t_eq, _) = gas.equilibrate("UV", 1200.0, rho0, &y_u).expect("UV equilibrium");
    for (kind, key, opt) in [
        ("gas_volume", "chem", "Equilibrium (fast chemistry)"),
        ("gas_volume", "chem", "Global one-step (Westbrook–Dryer)"),
    ] {
        assert_eq!((kind, key), ("gas_volume", "chem"));
        let r = closed_reactor(kind, "Fuel–air mixture", opt);
        let (t, p) = closed_state(&r, kind);
        // 1e-6: both models reach the end state within the first millisecond; observed 1e-12 and 6e-11.
        let (t_ref, tol) = if opt.starts_with("Equilibrium") { (t_eq, 1e-6) } else { (t_complete, 1e-6) };
        crate::common::measure(&format!("volume_chem_t_{}", opt.len()), t, t_ref);
        assert!(rel(t, t_ref) < tol, "{opt}: T = {t:.1} K vs {t_ref:.1} K");
        assert!(p > 2.0e5, "{opt}: constant-volume pressure rise too small, p = {p:.0} Pa");
        if opt.starts_with("Equilibrium") {
            assert!(t < t_complete - 200.0, "{opt}: dissociation must keep T = {t:.1} K below complete combustion {t_complete:.1} K");
        }
    }
}

#[test]
fn flowing_combustor_burns_the_injected_fuel_with_either_chemistry_model() {
    // Inlet flow through the 12 mm orifice at dp = 4 kPa, 1100 K: m_air = cd A sqrt(2 rho dp) = 4.1e-3 kg/s, so
    // 6e-5 kg/s of H2 is lean (phi = 34.3 m_fuel / m_air = 0.5) and burns completely; the gas in the 1 L chamber
    // is replaced within 0.04 to 0.08 s, so 0.6 s is seven or more residence times.
    let lhv = 119.96e6;
    let m_fuel = 6.0e-5;
    for (kind, key, opt) in [
        ("gas_combustor", "chem", "Detailed kinetics (Cantera)"),
        ("gas_combustor", "chem", "Global one-step (Westbrook–Dryer)"),
    ] {
        assert_eq!((kind, key), ("gas_combustor", "chem"));
        if opt.starts_with("Detailed") && !crate::require_cantera() {
            continue;
        }
        let mut bld = B::new("combustor_chem", "");
        bld.add("gas_setup", "GasSetup", 250.0, 260.0, &[("mech", ch(MECH_H2)), ("species_out", Value::Text("H2, H2O".into()))]);
        let sup = bld.add(
            "gas_ambient",
            "Supply",
            40.0,
            100.0,
            &[("p", f(FnSpec::Const { v: 1.08e5 })), ("T", f(FnSpec::Const { v: 1100.0 }))],
        );
        let in_or = bld.add("gas_orifice", "InOrif", 150.0, 100.0, &[("d", n(0.012)), ("cd", n(0.7))]);
        let comb = bld.add(
            kind,
            "Comb",
            280.0,
            100.0,
            &[
                ("v", n(1.0e-3)),
                ("p0", n(1.04e5)),
                ("T0", n(1100.0)),
                ("fuel_in", Value::Text("H2".into())),
                ("fuel_flow", f(FnSpec::Const { v: m_fuel })),
                ("fuel_T", n(300.0)),
                (key, ch(opt)),
                ("ignite", n(0.0)),
            ],
        );
        let out_or = bld.add("gas_orifice", "OutOrif", 410.0, 100.0, &[("d", n(0.015)), ("cd", n(0.7))]);
        let exh = bld.add(
            "gas_ambient",
            "Exhaust",
            520.0,
            100.0,
            &[("p", f(FnSpec::Const { v: 1.0e5 })), ("T", f(FnSpec::Const { v: 300.0 }))],
        );
        bld.con(sup, "node", in_or, "a");
        bld.con(in_or, "b", comb, "in");
        bld.con(comb, "out", out_or, "a");
        bld.con(out_or, "b", exh, "node");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.6;
        p.study.dt = 1.0e-3;
        p.study.out_dt = 0.01;
        let r = run(&p, 0);
        let hrr_series = channel(&r, "Comb", "heat release rate");
        let hrr_75 = hrr_series[hrr_series.len() * 3 / 4];
        let (t, hrr, x_h2o) = (last(&r, "Comb", "temperature"), last(&r, "Comb", "heat release rate"), last(&r, "Comb", "X H2O"));
        crate::common::measure(&format!("combustor_hrr_{}", opt.len()), hrr, m_fuel * lhv);
        assert!(t > 1500.0, "{opt}: did not burn, T = {t:.1} K");
        assert!(x_h2o > 0.05, "{opt}: X_H2O = {x_h2o:.4}");
        // Steady state: the heat release has settled over the last quarter of the run.
        assert!(rel(hrr, hrr_75) < 0.02, "{opt}: heat release not steady, {hrr_75:.0} W at 75 % of the run vs {hrr:.0} W");
        // All the injected fuel burns at steady state: the heat release equals the fuel enthalpy flow (the product
        // dissociation at about 2200 K takes a few percent; the measured value is printed for the final bound).
        assert!(rel(hrr, m_fuel * lhv) < 0.1, "{opt}: heat release {hrr:.0} W vs fuel flow x LHV {:.0} W", m_fuel * lhv);
    }
}

#[test]
fn ambient_mass_fraction_composition_fills_a_flow_through_volume() {
    // Reservoir of mass fractions O2 0.4 / N2 0.6 -> orifice -> stirred volume (initially air) -> orifice -> ambient.
    // After 1.5 s (about 15 residence times) the volume holds the reservoir mixture.
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml");
    let (y_o2, y_n2) = (0.4_f64, 0.6_f64);
    let x_o2 = (y_o2 / W_O2) / (y_o2 / W_O2 + y_n2 / W_N2);
    let _ = mech;
    for (kind, key, opt) in [("gas_ambient", "comp", "Mass fractions")] {
        let mut bld = B::new("ambient_composition", "");
        bld.add("gas_setup", "GasSetup", 250.0, 260.0, &[("mech", ch(MECH_H2)), ("species_out", Value::Text("O2, N2".into()))]);
        let sup = bld.add(
            kind,
            "Supply",
            40.0,
            100.0,
            &[
                ("p", f(FnSpec::Const { v: 1.2e5 })),
                ("T", f(FnSpec::Const { v: 300.0 })),
                (key, ch(opt)),
                ("x", Value::Text(format!("O2:{y_o2}, N2:{y_n2}"))),
            ],
        );
        let in_or = bld.add("gas_orifice", "InOrif", 150.0, 100.0, &[("d", n(0.01)), ("cd", n(0.7))]);
        let vol = bld.add("gas_volume", "Vol", 280.0, 100.0, &[("v", n(1.0e-3)), ("p0", n(1.1e5)), ("T0", n(300.0))]);
        let out_or = bld.add("gas_orifice", "OutOrif", 410.0, 100.0, &[("d", n(0.01)), ("cd", n(0.7))]);
        let exh = bld.add(
            "gas_ambient",
            "Exhaust",
            520.0,
            100.0,
            &[("p", f(FnSpec::Const { v: 1.0e5 })), ("T", f(FnSpec::Const { v: 300.0 }))],
        );
        bld.con(sup, "node", in_or, "a");
        bld.con(in_or, "b", vol, "a");
        bld.con(vol, "b", out_or, "a");
        bld.con(out_or, "b", exh, "node");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 1.5;
        p.study.dt = 1.0e-3;
        p.study.out_dt = 0.05;
        let r = run(&p, 0);
        let x_end = last(&r, "Vol", "X O2");
        let x_start = channel(&r, "Vol", "X O2")[0];
        crate::common::measure("ambient_mass_fraction_x_o2", x_end, x_o2);
        assert!(x_start < 0.25, "the volume starts as air, X_O2 = {x_start:.3}");
        // 1.5e-5: 1.5 s is 15 residence times, e^-15 = 3e-7, and the mole fraction of the end state is 7.6e-6 below the
        // reservoir mixture (observed).
        assert!(rel(x_end, x_o2) < 1.5e-5, "volume X_O2 = {x_end:.4} vs reservoir mixture {x_o2:.4}");
    }
}

#[test]
fn ambient_burned_composition_fills_a_flow_through_volume_with_the_combustion_products() {
    // Reservoir of the complete-combustion products of stoichiometric H2-air (2 H2O + 3.76 N2) -> orifice -> stirred
    // volume (initially air) -> orifice -> ambient. The stirred volume flushes with the time constant tau = m / mdot
    // = 0.14 s (measured: 1.5 s left 2.0e-5 of air mole fraction, which lowers X_H2O by 2.0e-5 relative and raises X_N2
    // by 0.21 times that, X_O2 4e-6); after 2.5 s (18 tau) the residual air is 1.5e-8 and the volume holds the
    // reservoir mixture: X_H2O = 2 / 5.76, X_N2 = 3.76 / 5.76, no oxygen and no fuel left.
    // The Gas Setup keeps H2 among its species so that the reduced mechanism still contains the fuel named by the burned
    // mode (the dedicated test of that case is `closed_duct_burned_composition_stays_at_the_initial_state`).
    let (x_h2o, x_n2) = (2.0_f64 / 5.76, 3.76_f64 / 5.76);
    for (kind, key, opt) in [("gas_ambient", "comp", "Burned fuel–air mixture")] {
        let mut bld = B::new("ambient_burned_composition", "");
        bld.add(
            "gas_setup",
            "GasSetup",
            250.0,
            260.0,
            &[("mech", ch(MECH_H2)), ("species_out", Value::Text("H2, O2, H2O, N2".into()))],
        );
        let sup = bld.add(
            kind,
            "Supply",
            40.0,
            100.0,
            &[
                ("p", f(FnSpec::Const { v: 1.2e5 })),
                ("T", f(FnSpec::Const { v: 300.0 })),
                (key, ch(opt)),
                ("fuel", Value::Text("H2".into())),
                ("phi", n(1.0)),
            ],
        );
        let in_or = bld.add("gas_orifice", "InOrif", 150.0, 100.0, &[("d", n(0.01)), ("cd", n(0.7))]);
        let vol = bld.add("gas_volume", "Vol", 280.0, 100.0, &[("v", n(1.0e-3)), ("p0", n(1.1e5)), ("T0", n(300.0))]);
        let out_or = bld.add("gas_orifice", "OutOrif", 410.0, 100.0, &[("d", n(0.01)), ("cd", n(0.7))]);
        let exh = bld.add(
            "gas_ambient",
            "Exhaust",
            520.0,
            100.0,
            &[("p", f(FnSpec::Const { v: 1.0e5 })), ("T", f(FnSpec::Const { v: 300.0 }))],
        );
        bld.con(sup, "node", in_or, "a");
        bld.con(in_or, "b", vol, "a");
        bld.con(vol, "b", out_or, "a");
        bld.con(out_or, "b", exh, "node");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 2.5;
        p.study.dt = 1.0e-3;
        p.study.out_dt = 0.05;
        let r = run(&p, 0);
        let (xh, xn, xo, xf) =
            (last(&r, "Vol", "X H2O"), last(&r, "Vol", "X N2"), last(&r, "Vol", "X O2"), last(&r, "Vol", "X H2"));
        crate::common::measure("ambient_burned_x_h2o", xh, x_h2o);
        crate::common::measure("ambient_burned_x_n2", xn, x_n2);
        // 1e-5: residual air 1.5e-8 after 18 time constants, so the bound is set by the composition itself (a wrong
        // burned mixture, e.g. missing the N2 share, would miss by 1e-1)
        assert!(rel(xh, x_h2o) < 1e-5, "{kind} {opt}: volume X_H2O = {xh:.5} vs products {x_h2o:.5}");
        assert!(rel(xn, x_n2) < 1e-5, "{kind} {opt}: volume X_N2 = {xn:.5} vs products {x_n2:.5}");
        assert!(xo < 1e-6 && xf < 1e-6, "{kind} {opt}: no oxygen or fuel in the products, X_O2 = {xo:.2e}, X_H2 = {xf:.2e}");
    }
}

// ---------------------------------------------------------------------------------------------
// Compression of an initial composition: cylinder and rotor
// ---------------------------------------------------------------------------------------------

/// Pressure ratio p2/p0 of the reversible adiabatic compression by `cr` of `mix` from `t0` (variable c_p).
fn compression_pressure_ratio(mix: &thermo::Mix, t0: f64, cr: f64) -> f64 {
    let r = mix.r;
    let target = r * cr.ln();
    let integral = |t2: f64| -> f64 {
        let n_steps = 4000;
        let h = (t2 - t0) / n_steps as f64;
        (0..n_steps)
            .map(|k| {
                let t = t0 + (k as f64 + 0.5) * h;
                (mix.cp(t) - r) / t * h
            })
            .sum()
    };
    let (mut lo, mut hi) = (t0, 4000.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if integral(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    cr * (0.5 * (lo + hi)) / t0
}

/// Text of air as mass fractions (O2:1, N2:3.76 by moles).
fn air_mass_fractions() -> String {
    let (a, b) = (W_O2, 3.76 * W_N2);
    format!("O2:{:.8}, N2:{:.8}", a / (a + b), b / (a + b))
}

/// Peak pressure of the motored, adiabatic cylinder (compression ratio 10, p0 = 1 bar, T0 = 300 K) with composition
/// `opt`, and the adiabatic-compression reference `ratio * p0` from the integrated mixture heat capacity.
fn cylinder_peak_vs_reference(opt: &str, ratio_air: f64, ratio_burned: f64) {
    const CR: f64 = 10.0;
    const P0: f64 = 1.0e5;
    const T0: f64 = 300.0;
    let mut attrs: Vec<(&str, Value)> = vec![
        ("bore", n(0.086)),
        ("stroke", n(0.086)),
        ("rod", n(0.145)),
        ("cr", n(CR)),
        ("rpm", n(1200.0)),
        ("phase", n(-180.0)),
        ("iv_lift", n(0.0)),
        ("ev_lift", n(0.0)),
        ("comb", ch("Motored (no combustion)")),
        ("ht", ch("Adiabatic")),
        ("p0", n(P0)),
        ("T0", n(T0)),
        ("comp", ch(opt)),
        ("fuel", Value::Text("CH4".into())),
        ("phi", n(1.0)),
    ];
    match opt {
        "Mass fractions" => attrs.push(("x", Value::Text(air_mass_fractions()))),
        "Mole fractions" => attrs.push(("x", Value::Text("O2:1, N2:3.76".into()))),
        _ => {}
    }
    let mut b = B::new("cylinder_comp", "");
    b.add("gas_cylinder", "Cylinder", 100.0, 100.0, &attrs);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    let r = run(&b.p, 0);
    let p_max = channel(&r, "Cylinder", "pressure").iter().cloned().fold(f64::MIN, f64::max);
    let expected = if opt == "Burned fuel–air mixture" { ratio_burned } else { ratio_air } * P0;
    crate::common::measure(&format!("cylinder_pmax_{}", opt.len()), p_max, expected);
    // 3e-6: the 20 us integration step and the 100 us output samples at TDC give -1.5e-6 and -1.4e-6 (observed) for the
    // mass- and mole-fraction rows and -1.2e-6 for the burned mixture; the maximum of the sampled pressure is flat near TDC.
    assert!(rel(p_max, expected) < 3e-6, "{opt}: peak pressure {p_max:.0} Pa vs adiabatic compression {expected:.0} Pa");
}

fn cylinder_compression_ratios() -> (f64, f64) {
    let mech = thermo::load("gri30.yaml", "").expect("load gri30.yaml");
    let y_air = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let y_burned = {
        let y_u = mech.fuel_air("CH4", "O2:1, N2:3.76", 1.0).unwrap();
        mech.complete_combustion(&y_u).unwrap()
    };
    (
        compression_pressure_ratio(&mech.mix(&y_air), 300.0, 10.0),
        compression_pressure_ratio(&mech.mix(&y_burned), 300.0, 10.0),
    )
}

#[test]
fn cylinder_initial_composition_sets_the_compression_pressure_ratio() {
    let (ratio_air, ratio_burned) = cylinder_compression_ratios();
    for (kind, key, opt) in [("gas_cylinder", "comp", "Mass fractions"), ("gas_cylinder", "comp", "Mole fractions")] {
        assert_eq!((kind, key), ("gas_cylinder", "comp"));
        cylinder_peak_vs_reference(opt, ratio_air, ratio_burned);
    }
    assert!(ratio_burned < ratio_air - 1.0, "burned products (lower gamma) must compress to a lower pressure ratio");
}

#[test]
fn cylinder_burned_composition_compresses_with_the_gamma_of_the_products() {
    let (ratio_air, ratio_burned) = cylinder_compression_ratios();
    for (kind, key, opt) in [("gas_cylinder", "comp", "Burned fuel–air mixture")] {
        assert_eq!((kind, key), ("gas_cylinder", "comp"));
        cylinder_peak_vs_reference(opt, ratio_air, ratio_burned);
    }
}

/// Lowest temperature of an isentropic expansion of `mix` from `t0` through the volume ratio `cr`:
/// the integral of (c_p - R) / T dT from t_min to t0 equals R ln(cr).
fn expansion_end_temperature(mix: &thermo::Mix, t0: f64, cr: f64) -> f64 {
    let r = mix.r;
    let target = r * cr.ln();
    let integral = |t1: f64| -> f64 {
        let n_steps = 4000;
        let h = (t0 - t1) / n_steps as f64;
        (0..n_steps)
            .map(|k| {
                let t = t1 + (k as f64 + 0.5) * h;
                (mix.cp(t) - r) / t * h
            })
            .sum()
    };
    let (mut lo, mut hi) = (1.0, t0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if integral(mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Minimum chamber pressure of a motored rotor (shut ports, no apex leakage, adiabatic walls) started at firing TDC
/// with composition `comp`, and the isentropic reference p_min = p0 T_min / (T0 r_c).
fn rotor_min_pressure_vs_reference(comp: &str, x: Option<String>) -> (f64, f64, f64) {
    const RC: f64 = 10.0;
    const P0: f64 = 101_325.0;
    const T0: f64 = 600.0;
    let mut attrs: Vec<(&str, Value)> = vec![
        ("comb", ch("Motored (no combustion)")),
        ("ht", ch("Adiabatic")),
        ("apex_clearance", n(0.0)),
        ("a_in", n(1e-9)),
        ("a_ex", n(1e-9)),
        ("rpm", n(3000.0)),
        ("rc", n(RC)),
        ("p0", n(P0)),
        ("T0", n(T0)),
        ("comp", ch(comp)),
        ("fuel", Value::Text("CH4".into())),
        ("phi", n(1.0)),
    ];
    if let Some(text) = x {
        attrs.push(("x", Value::Text(text)));
    }
    let mut b = B::new("rotor_comp", "");
    b.add("gas_rotary_rotor", "Rotor", 100.0, 100.0, &attrs);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.04;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    let r = run(&b.p, 0);
    let pc = channel(&r, "Rotor", "chamber 1 pressure");
    let p_min = pc.iter().cloned().fold(f64::MAX, f64::min);
    let p_max = pc.iter().cloned().fold(f64::MIN, f64::max);
    let mech = thermo::load("gri30.yaml", "").expect("load gri30.yaml");
    let y = if comp == "Burned fuel–air mixture" {
        let y_u = mech.fuel_air("CH4", "O2:1, N2:3.76", 1.0).unwrap();
        mech.complete_combustion(&y_u).unwrap()
    } else {
        mech.y_of_x("O2:1, N2:3.76").unwrap()
    };
    let t_min = expansion_end_temperature(&mech.mix(&y), T0, RC);
    (p_min, p_max / P0, P0 * t_min / (T0 * RC))
}

#[test]
fn rotary_rotor_initial_composition_changes_the_expansion_minimum_through_gamma() {
    // Ports shut (1e-9 m2), no apex leakage, adiabatic walls, motored. Chamber 1 starts at firing TDC (minimum
    // volume V_c), expands to V_c r_c at 270 deg and returns, so the chamber pressure is p0 at TDC and has its
    // minimum p0 T_min / (T0 r_c) at the expansion BDC, with T_min from the isentropic integral of (c_p - R) / T
    // of the composition. Air, and air given as explicit mole or mass fractions, agree.
    for (kind, key, opt) in [
        ("gas_rotary_rotor", "comp", "Air (Gas Setup oxidizer)"),
        ("gas_rotary_rotor", "comp", "Mass fractions"),
        ("gas_rotary_rotor", "comp", "Mole fractions"),
    ] {
        assert_eq!((kind, key), ("gas_rotary_rotor", "comp"));
        let x = match opt {
            "Mass fractions" => Some(air_mass_fractions()),
            "Mole fractions" => Some("O2:1, N2:3.76".to_string()),
            _ => None,
        };
        let (p_min, peak_over_p0, expected) = rotor_min_pressure_vs_reference(opt, x);
        crate::common::measure(&format!("rotor_pmin_{}", opt.len()), p_min, expected);
        crate::common::measure(&format!("rotor_peak_over_p0_{}", opt.len()), peak_over_p0, 1.0);
        // Output samples every 100 us (1.8 deg of e-shaft) around the flat minimum and the 20 us step: +2.9e-5 observed
        // (air and the mixture in both composition modes), bound 1e-4.
        assert!(rel(p_min, expected) < 1e-4, "{opt}: minimum pressure {p_min:.0} Pa vs isentropic expansion {expected:.0} Pa");
        // The chamber is back at the initial state at the next TDC; observed +1.2e-4 for air.
        assert!((peak_over_p0 - 1.0).abs() < 3e-4, "{opt}: peak pressure / p0 = {peak_over_p0:.6}");
    }
}

#[test]
fn rotary_rotor_burned_composition_expands_with_the_gamma_of_the_products() {
    for (kind, key, opt) in [("gas_rotary_rotor", "comp", "Burned fuel–air mixture")] {
        assert_eq!((kind, key), ("gas_rotary_rotor", "comp"));
        let (p_min, _, expected) = rotor_min_pressure_vs_reference(opt, None);
        crate::common::measure("rotor_pmin_burned", p_min, expected);
        // +2.6e-5 observed (sampling of the flat minimum and the 20 us step), bound 1e-4
        assert!(rel(p_min, expected) < 1e-4, "{opt}: minimum pressure {p_min:.0} Pa vs isentropic expansion {expected:.0} Pa");
    }
}

// ---------------------------------------------------------------------------------------------
// Reactive duct: friction and wall heat
// ---------------------------------------------------------------------------------------------

fn duct_between_reservoirs(extra: &[(&str, Value)], p_in: f64, p_out: f64, t_in: f64, t_end: f64, out_dt: f64) -> CaseResult {
    let mut bld = B::new("duct_flow", "");
    bld.add(
        "gas_setup",
        "GasSetup",
        0.0,
        200.0,
        &[("mech", ch(MECH_H2)), ("species_out", Value::Text(String::new())), ("p_amb", n(p_out)), ("T_amb", n(t_in))],
    );
    let src = bld.add(
        "gas_ambient",
        "Reservoir",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p_in })), ("T", f(FnSpec::Const { v: t_in }))],
    );
    let mut attrs: Vec<(&str, Value)> = vec![
        ("comp", ch("Air (Gas Setup oxidizer)")),
        ("inj_area", n(0.0)),
        ("exit_area", n(0.0)),
        ("ignite", b(false)),
        ("p0", n(p_out)),
        ("T0", n(t_in)),
    ];
    attrs.extend(extra.iter().cloned());
    let duct = bld.add("gas_duct", "Duct", 200.0, 0.0, &attrs);
    let out = bld.add(
        "gas_ambient",
        "Exhaust",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p_out })), ("T", f(FnSpec::Const { v: t_in }))],
    );
    bld.con(src, "node", duct, "a");
    bld.con(duct, "b", out, "node");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = if t_end > 0.5 { 2e-4 } else { 1e-3 };
    p.study.out_dt = out_dt;
    run(&p, 0)
}

#[test]
fn duct_constant_darcy_factor_sets_the_flow_for_a_given_pressure_difference() {
    // L/D = 50, f_D = 0.02, 1 kPa above ambient: dp = (f L / D + 1) rho u^2 / 2 with the mean density (0.5 %: the
    // incompressible form at Mach 0.09 neglects the density change along the duct; -0.28 % observed).
    let (l, d, fd, p_amb, dp) = (2.0, 0.04, 0.02, 1.0e5, 1000.0);
    let area = 0.25 * std::f64::consts::PI * d * d;
    for (kind, key, opt) in [("gas_duct", "friction", "Constant Darcy factor")] {
        assert_eq!(kind, "gas_duct");
        let r = duct_between_reservoirs(
            &[("length", n(l)), ("area", n(area)), ("ncells", i(40)), (key, ch(opt)), ("f_d", n(fd))],
            p_amb + dp,
            p_amb,
            300.0,
            1.0,
            1e-2,
        );
        let mech = thermo::load("gri30.yaml", "").unwrap();
        let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
        let rho = (p_amb + 0.5 * dp) / (mix.r * 300.0);
        let u = (dp / ((fd * l / d + 1.0) * 0.5 * rho)).sqrt();
        let md = last(&r, "Duct", "mass flow a");
        crate::common::measure("duct_darcy_mass_flow", md, rho * u * area);
        assert!(rel(md, rho * u * area) < 5e-3, "mass flow {md} kg/s vs {} kg/s (u = {u} m/s)", rho * u * area);
        assert!(rel(last(&r, "Duct", "mass flow b"), md) < 0.005, "steady flow: the same mass leaves at b");
    }
}

#[test]
fn duct_dittus_boelter_wall_heat_matches_the_ntu_formula() {
    const D: f64 = 0.02;
    const L: f64 = 1.5;
    const T_IN: f64 = 300.0;
    let area = 0.25 * std::f64::consts::PI * D * D;
    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml");
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    for (kind, key, opt) in [("gas_duct", "heat", "Wall temperature (Dittus–Boelter)")] {
        assert_eq!(kind, "gas_duct");
        for t_wall in [400.0_f64, 250.0] {
            let r = duct_between_reservoirs(
                &[
                    ("length", n(L)),
                    ("area", n(area)),
                    ("ncells", i(60)),
                    ("friction", ch("Smooth wall (Blasius)")),
                    (key, ch(opt)),
                    ("T_wall", n(t_wall)),
                ],
                1.03e5,
                1.0e5,
                T_IN,
                0.20,
                0.01,
            );
            let mb = last(&r, "Duct", "mass flow b");
            let t0_out = last(&r, "Exhaust", "outflow temperature");
            let t_film = 0.5 * (T_IN + t0_out);
            let mu = 1.458e-6 * t_film.powf(1.5) / (t_film + 110.4);
            let cp = air.cp(t_film);
            let re = 4.0 * mb / (std::f64::consts::PI * D * mu);
            let pr: f64 = 0.7;
            let nu = 0.023 * re.powf(0.8) * pr.powf(0.4);
            let h = nu * (mu * cp / pr) / D;
            let ntu = h * std::f64::consts::PI * D * L / (mb * cp);
            let t_ref = t_wall - (t_wall - T_IN) * (-ntu).exp();
            crate::common::measure(&format!("duct_db_t_out_{t_wall}"), t0_out, t_ref);
            assert!(re > 4000.0, "T_wall = {t_wall} K: Re = {re:.0}");
            // 1.2 K: the film-temperature property evaluation of the closed form against the cell-wise model
            // (+0.70 K and +0.65 K observed).
            assert!(
                (t0_out - t_ref).abs() < 1.2,
                "T_wall = {t_wall} K: T0_out = {t0_out:.2} K vs NTU formula {t_ref:.2} K (NTU = {ntu:.3}, Re = {re:.0})"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Finite-volume rocket nozzle options
// ---------------------------------------------------------------------------------------------

#[test]
fn nozzle_3d_model_without_asymmetry_reproduces_the_2d_solution() {
    if !crate::require_cantera() || crate::common::skip_if_slow("3D finite-volume nozzle") {
        return;
    }
    use omp::gas::nozzle::{CHEM_FROZEN, MODEL_2D};
    for (kind, key, opt) in [("gas_rocket_nozzle", "model", "3D (finite volume)")] {
        assert_eq!((kind, key), ("gas_rocket_nozzle", "model"));
        let r2 = run(&nozzle_fv(MODEL_2D, CHEM_FROZEN, true, 1197.0, 1e-3, 2e-4, (48, 8, 16)), 1);
        let r3 = run(&nozzle_fv(opt, CHEM_FROZEN, true, 1197.0, 1e-3, 2e-4, (48, 8, 12)), 1);
        // 0.4 % on the thrust coefficient: the truncation error of the 12-sided core cell against the 2D axis ring,
        // -0.21 % observed on this grid pair.
        let (c3, c2) = (
            metric(&r3, "Nozzle", "thrust coefficient (final, transient)"),
            metric(&r2, "Nozzle", "thrust coefficient (final, transient)"),
        );
        crate::common::measure("nozzle3d_cf", c3, c2);
        assert!(rel(c3, c2) < 4e-3, "C_F: 3D {c3} vs 2D {c2}");
        let thrust = metric(&r3, "Nozzle", "thrust (final, transient)");
        let side = metric(&r3, "Nozzle", "side force (final, transient)");
        assert!(thrust > 1e3, "thrust {thrust} N");
        assert!(side.abs() < 1e-6 * thrust, "axisymmetric flow must have no side force: {side} N of {thrust} N");
    }
}

#[test]
fn nozzle_external_region_cross_flow_loads_the_nozzle_sideways() {
    if !crate::require_cantera() || crate::common::skip_if_slow("3D nozzle with external region") {
        return;
    }
    use omp::gas::nozzle::{CHEM_FROZEN, MODEL_3D};
    for (kind, key, opt) in [("gas_rocket_nozzle", "domain", "External region (plume, ambient flow)")] {
        assert_eq!(kind, "gas_rocket_nozzle");
        let cell_run = |v_amb: [f64; 3]| -> CaseResult {
            let mut p = nozzle_fv(MODEL_3D, CHEM_FROZEN, true, 5.0e5, 1.2e-3, 1e-4, (40, 6, 12));
            for (k, v) in [
                (key, Value::Choice(opt.into())),
                ("ext_nx", Value::Int(12)),
                ("ext_nr", Value::Int(4)),
                ("ext_len", Value::Num(8.0)),
                ("ext_rad", Value::Num(2.5)),
                ("v_amb", Value::Vec3(v_amb)),
                ("field_every", Value::Int(1000)),
            ] {
                set_attr(&mut p, "gas_rocket_nozzle", k, v);
            }
            run(&p, 1)
        };
        let max_abs = |r: &CaseResult, name: &str| channel(r, "Nozzle", name).iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let calm = cell_run([0.0; 3]);
        let windy = cell_run([0.0, 0.0, 150.0]);
        let thrust = max_abs(&calm, "thrust");
        assert!(thrust > 1e3, "thrust {thrust} N");
        let f0 = max_abs(&calm, "side force");
        assert!(f0 < 1e-6 * thrust, "side force without cross flow {f0} N (thrust {thrust} N)");
        // q A_e: dynamic pressure of the 150 m/s cross flow at 5 bar, 300 K air on the exit area (r_e = 25 mm sqrt(40))
        let rho = 5.0e5 * 0.02897 / (8.314 * 300.0);
        let a_e = std::f64::consts::PI * 0.025f64.powi(2) * 40.0;
        let q_a = 0.5 * rho * 150.0f64.powi(2) * a_e;
        let f1 = max_abs(&windy, "side force");
        crate::common::measure("nozzle_external_side_force_over_qa", f1 / q_a, f64::NAN);
        assert!(f1 > 10.0 * f0.max(1e-6), "side force with cross flow {f1} N vs {f0} N without");
        assert!(f1 > 0.01 * q_a && f1 < 5.0e5 * a_e, "side force {f1} N, q A_e = {q_a} N, p_b A_e = {} N", 5.0e5 * a_e);
        assert!(max_abs(&windy, "side force (normal direction)") < 1e-6 * f1, "force normal to the cross-flow plane");
        let bal = metric(&windy, "Nozzle", "mass balance error (relative to the inflow)");
        assert!(bal.abs() < 1e-6, "mass balance error {bal}");
    }
}

#[test]
fn nozzle_finite_rate_kinetics_match_the_cantera_constant_volume_reactor() {
    if !crate::require_cantera() {
        return;
    }
    use omp::gas::nozzle::MODEL_2D;
    for (kind, key, opt) in [("gas_rocket_nozzle", "chem", "Finite-rate kinetics (Cantera)")] {
        assert_eq!((kind, key), ("gas_rocket_nozzle", "chem"));
        let p = nozzle_fv(MODEL_2D, opt, true, 1197.0, 2e-5, 1e-5, (24, 6, 16));
        let r = run(&p, 1);
        let line = r
            .log
            .iter()
            .find(|l| l.contains("native kinetics against Cantera"))
            .unwrap_or_else(|| panic!("no kinetics check in the log:\n{}", r.log.join("\n")));
        let number_after = |key: &str, end: &str| -> f64 {
            let s = line.split(key).nth(1).unwrap_or_else(|| panic!("'{key}' not in: {line}"));
            let t = s.split(end).next().unwrap();
            t.trim().parse::<f64>().unwrap_or_else(|_| panic!("number '{t}' after '{key}' in: {line}"))
        };
        let t_start = number_after("reactor from the chamber gas at ", " K");
        let t_nat = number_after("20 µs): T ", " K (Cantera");
        let t_ct = number_after("(Cantera ", " K, start");
        let dy = number_after("largest mass-fraction difference ", " (");
        assert!((t_start - 0.7 * 3595.0).abs() < 1.0, "start temperature {t_start} K");
        assert!(t_ct - t_start > 300.0, "Cantera reactor T {t_ct} K from {t_start} K: no reaction");
        assert!((t_nat - t_ct).abs() < 1.0, "native T {t_nat} K vs Cantera {t_ct} K");
        assert!(dy < 1e-5, "largest mass-fraction difference {dy} vs Cantera");
    }
}

#[test]
fn nozzle_double_flux_contacts_keep_the_integral_thrust_of_the_conservative_scheme() {
    if !crate::require_cantera() || crate::common::skip_if_slow("nozzle double-flux start-up") {
        return;
    }
    use omp::gas::nozzle::{CHEM_FROZEN, MODEL_2D};
    // Cold-fill start-up (propellant ramped over 0.5 ms into 1 atm N2 at 300 K, back pressure 1.2 kPa), 1 ms on a
    // coarse 48 x 8 grid: the double-flux treatment removes the pressure oscillation at the contacts but does not
    // conserve the energy of the numerically mixed cells (1.25 % to 3 % of the sensible inflow energy in a 2 ms
    // start-up), so the integral thrust of the still developing flow differs from the conservative scheme by a
    // percent-level amount on this grid: -1.86 % observed (the 100 x 24 grid of the example over 2 ms agrees to 1e-5,
    // where the contact is resolved). Bound: 3 %, about 1.6 times the observed difference.
    let run_contact = |contact: &str| -> CaseResult {
        let mut p = nozzle_fv(MODEL_2D, CHEM_FROZEN, false, 1.2e3, 1.0e-3, 2e-4, (48, 8, 16));
        set_attr(&mut p, "gas_rocket_nozzle", "contact", ch(contact));
        run(&p, 1)
    };
    for (kind, key, opt) in [(
        "gas_rocket_nozzle",
        "contact",
        "Double flux (pressure-preserving, energy not conserved)",
    )] {
        assert_eq!((kind, key), ("gas_rocket_nozzle", "contact"));
        let cons = run_contact("Conservative");
        let dflux = run_contact(opt);
        for name in ["thrust (final, transient)", "specific impulse (final, transient)"] {
            let (a, b) = (metric(&dflux, "Nozzle", name), metric(&cons, "Nozzle", name));
            crate::common::measure(&format!("nozzle_double_flux_{}", name.len()), a, b);
            assert!(a.is_finite() && b > 0.0, "{name}: {a} / {b}");
            assert!(rel(a, b) < 3e-2, "{name}: double flux {a} vs conservative {b}");
        }
    }
}
