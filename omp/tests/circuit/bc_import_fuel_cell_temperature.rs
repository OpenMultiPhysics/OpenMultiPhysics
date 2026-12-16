//! Boundary temperature imported by the fuel-cell analysis component from the thermal kinds wired to its `thermal`
//! interface (`th_temperature` and `th_convection`), at two temperatures.
//!
//! The stack reads the temperature once at assembly and uses it in the reversible voltage and in the Nafion
//! conductivity. References (open literature): the reversible cell voltage of H2 + 1/2 O2 -> H2O(l) is
//! E0 = 1.229 V at 298.15 K and falls with temperature by dE0/dT = dS/(nF), dS = -163.3 J/(mol K) (O'Hayre et al.,
//! Fuel Cell Fundamentals), so for a fixed gas composition
//!
//!   E(T) = 1.229 V + dS/(2F) (T - 298.15 K) + (R T / 2F) ln( p_H2 sqrt(p_O2) / a_w ),
//!
//! with the partial pressures p_H2 = 2 bar x 0.90 / 1 atm and p_O2 = 2 bar x 0.21 / 1 atm of the PEMFC default gas
//! (the anode is 90 % hydrogen, the cathode is air) and a_w = 1. The membrane conductivity of Springer et al. (1991)
//! at the water content of a_w = 1 depends on temperature as sigma(T) ~ exp(1268 (1/303 - 1/T)), so
//! sigma(T2) / sigma(T1) = exp(1268 (1/T1 - 1/T2)).
//!
//! Tolerance: 1 mV on E (the component's own entropy coefficient 0.85 mV/K differs from -dS/(2F) = 0.846 mV/K by
//! 0.004 mV/K, i.e. 0.3 mV over the 75 K span used), and 1e-6 on the conductivity ratio (exact Arrhenius factor).
//! The temperature term is 50 mV over the two test temperatures, so an import in degrees Celsius, a missing import or
//! a swapped sign cannot pass. A thermal node without a fixed temperature (`th_mass`) is not a boundary: the stack
//! keeps its own `temp`.

use crate::support::metric;
use omp::demos::{B, f, n};
use omp::electrochem::comps::{FUEL_CELL, run_standalone, validate};
use omp::model::{FnSpec, Project};

const R: f64 = 8.314_462_618;
const F: f64 = 96_485.332_12;
const P_REF: f64 = 101_325.0;

fn e_rev(t: f64) -> f64 {
    let (p_h2, p_o2, a_w) = (2.0e5 * 0.90 / P_REF, 2.0e5 * 0.21 / P_REF, 1.0_f64);
    1.229 - 163.3 / (2.0 * F) * (t - 298.15) + R * t / (2.0 * F) * (p_h2 * p_o2.sqrt() / a_w).ln()
}

/// Stack with its own operating temperature 353.15 K and one thermal boundary kind wired to `thermal`.
fn stack_with(kind: &str, iface: &str, params: &[(&str, omp::model::Value)]) -> Project {
    let mut b = B::new("fuel cell with a thermal boundary", "");
    let s = b.add(FUEL_CELL, "Stack", 0.0, 0.0, &[("temp", n(353.15))]);
    let bc = b.add(kind, "Boundary", 200.0, 0.0, params);
    b.con(s, "thermal", bc, iface);
    b.p
}

fn nernst_and_sigma_ex(p: &Project, expect_warning: bool) -> (f64, f64) {
    let mut issues = Vec::new();
    validate(p, &mut issues);
    let errs: Vec<_> = issues.iter().filter(|i| i.error).collect();
    assert!(errs.is_empty(), "model check errors: {errs:?}");
    if expect_warning {
        assert!(issues.iter().any(|i| !i.error), "expected warning for unaccepted thermal kind, got {issues:?}");
    } else {
        assert!(issues.is_empty(), "model check: {issues:?}");
    }
    let r = run_standalone(p, 0).expect("fuel cell run");
    (metric(&r, "Stack", "Nernst reversible voltage"), metric(&r, "Stack", "electrolyte conductivity"))
}

fn nernst_and_sigma(p: &Project) -> (f64, f64) {
    nernst_and_sigma_ex(p, false)
}

#[test]
fn fixed_temperature_boundary_sets_the_reversible_voltage_and_conductivity() {
    let (t1, t2) = (313.15, 373.15);
    let (e1, s1) = nernst_and_sigma(&stack_with("th_temperature", "node", &[("T", f(FnSpec::Const { v: t1 }))]));
    let (e2, s2) = nernst_and_sigma(&stack_with("th_temperature", "node", &[("T", f(FnSpec::Const { v: t2 }))]));
    for (label, got, t) in [("313.15 K", e1, t1), ("373.15 K", e2, t2)] {
        assert!((got - e_rev(t)).abs() < 1e-3, "E at {label}: got {got:.5} V, expected {:.5} V", e_rev(t));
    }
    // the difference isolates the entropy term from the (unchanged) gas composition
    let d_e = e2 - e1;
    assert!(
        (d_e - (e_rev(t2) - e_rev(t1))).abs() < 1e-3,
        "E(T2) - E(T1) = {d_e:.5} V, expected {:.5} V",
        e_rev(t2) - e_rev(t1)
    );
    assert!(d_e < -0.04, "the reversible voltage must fall by about 0.85 mV/K, got {d_e:.5} V over 60 K");
    // the same temperature drives the conductivity
    let want = (1268.0 * (1.0 / t1 - 1.0 / t2)).exp();
    assert!(((s2 / s1) / want - 1.0).abs() < 1e-6, "sigma ratio {} vs {want}", s2 / s1);
}

#[test]
fn convection_boundary_imports_the_fluid_temperature() {
    // th_convection with its 'fluid' interface open carries the ambient fluid temperature Tf
    let tf = 333.15;
    let (e, s) = nernst_and_sigma(&stack_with("th_convection", "surface", &[("Tf", f(FnSpec::Const { v: tf }))]));
    assert!((e - e_rev(tf)).abs() < 1e-3, "E at Tf = {tf} K: got {e:.5} V, expected {:.5} V", e_rev(tf));
    let (_, s_own) = nernst_and_sigma(&{
        let mut b = B::new("stack alone", "");
        b.add(FUEL_CELL, "Stack", 0.0, 0.0, &[("temp", n(353.15))]);
        b.p
    });
    let want = (1268.0 * (1.0 / 353.15 - 1.0 / tf)).exp();
    assert!(((s / s_own) / want - 1.0).abs() < 1e-6, "sigma(Tf) / sigma(own) = {} vs {want}", s / s_own);
}

#[test]
fn thermal_node_without_a_fixed_temperature_is_not_a_boundary() {
    // a heat capacity is not a temperature boundary: the stack warns and keeps its own operating temperature
    let (e, _) = nernst_and_sigma_ex(&stack_with("th_mass", "node", &[("T0", n(300.0))]), true);
    assert!(
        (e - e_rev(353.15)).abs() < 1e-3,
        "E with an unaccepted kind wired: got {e:.5} V, expected {:.5} V (own temperature)",
        e_rev(353.15)
    );
}
