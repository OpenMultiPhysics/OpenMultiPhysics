//! 3D finite-volume nozzle with an external region (plume and ambient gas outside the exit plane) in a test cell at
//! 5 bar: a cross flow of 150 m/s makes the flow asymmetric and loads the engine sideways; without it the flow is
//! axisymmetric and the side force vanishes.
//!
//! Reference:
//! * Symmetry: the nozzle, the chamber, the ambient state and the start are axisymmetric, so without a cross flow the
//!   exact side force is zero, and the discrete 3D solution (inviscid, rings of 12 cells) keeps it at round-off
//!   (5e-10 N against a thrust of 9 … 34 kN, measured). With the cross flow in the plane of the reference direction
//!   (+z here) the flow keeps its mirror symmetry about that plane: the force component normal to it stays zero
//!   (6e-10 N measured) while the component along it does not.
//! * Scale of the side load: the cross flow has the dynamic pressure q = ½ ρ_amb v² with ρ_amb = p_b M / (R T) =
//!   5e5 · 0.02897 / (8.314 · 300) = 5.8 kg/m³ for the air of the ambient node, q = 65 kPa; acting on the 0.0785 m²
//!   exit area (r_e = 25 mm · √40 = 158 mm) this is q A_e = 5.1 kN. A side load from the asymmetry of the plume and of
//!   the shock in the bell is a fraction of that: the run shows 3.6 kN (0.7 q A_e) after 1.2 ms on this coarse grid
//!   (0.5 … 3 kN on 80×12×24 + 30×8 cells), and it cannot exceed the force of the ambient pressure on the exit area,
//!   p_b A_e = 39 kN.
//! * Mass is conserved to round-off with the far-field boundaries (1.8e-12 of the inflow measured).
//!
//! The inviscid model has no boundary layer and no flow separation, so the quantitative side load of a real nozzle
//! is not predicted; the checks are the symmetry properties, a side force at least 10× the round-off level and
//! of the order of q A_e (≥ 1 % of it, ≤ p_b A_e), and conservation.
//!
//! Run: 40×6×12 nozzle cells + 12×4 external cells (3 750 cells), steady start, 1.2 ms (3 600 flow steps, 14 million
//! cell updates per run, two runs): about 15 s each in release mode.

use crate::common::*;
use omp::gas::nozzle::{CHEM_FROZEN, DOMAIN_EXT, MODEL_3D};

fn cell_run(v_amb: [f64; 3]) -> CaseResult {
    let mut p = nozzle_fv(MODEL_3D, CHEM_FROZEN, true, 5.0e5, 1.2e-3, 1e-4, (40, 6, 12));
    for (key, v) in [
        ("domain", Value::Choice(DOMAIN_EXT.into())),
        ("ext_nx", Value::Int(12)),
        ("ext_nr", Value::Int(4)),
        ("ext_len", Value::Num(8.0)),
        ("ext_rad", Value::Num(2.5)),
        ("v_amb", Value::Vec3(v_amb)),
        ("field_every", Value::Int(1000)),
    ] {
        set_attr(&mut p, "gas_rocket_nozzle", key, v);
    }
    run(&p, 1)
}

fn max_abs(r: &CaseResult, name: &str) -> f64 {
    channel(r, "Nozzle", name).iter().fold(0.0f64, |a, v| a.max(v.abs()))
}

#[test]
fn cross_flow_loads_the_nozzle_sideways_and_no_cross_flow_does_not() {
    if !omp::gas::cantera::available() {
        return;
    }
    let calm = cell_run([0.0, 0.0, 0.0]);
    let windy = cell_run([0.0, 0.0, 150.0]);

    let thrust = max_abs(&calm, "thrust");
    assert!(thrust > 1e3, "thrust {thrust} N");
    let f0 = max_abs(&calm, "side force");
    assert!(f0 < 1e-6 * thrust, "side force without cross flow {f0} N (thrust {thrust} N)");
    assert!(max_abs(&calm, "side moment (throat)") < 1e-6 * thrust * 0.025, "side moment without cross flow");

    let f1 = max_abs(&windy, "side force");
    let (rho, a_e) = (5.0e5 * 0.02897 / (8.314 * 300.0), std::f64::consts::PI * 0.025f64.powi(2) * 40.0);
    let q_a = 0.5 * rho * 150.0f64.powi(2) * a_e;
    assert!((q_a - 5.1e3).abs() < 0.2e3, "q·A_e = {q_a} N");
    assert!(f1 > 10.0 * f0.max(1e-6), "side force with cross flow {f1} N vs {f0} N without");
    assert!(f1 > 0.01 * q_a && f1 < 5.0e5 * a_e, "side force {f1} N, q·A_e = {q_a} N, p_b·A_e = {} N", 5.0e5 * a_e);
    // mirror symmetry about the plane of the cross flow: the normal component stays at round-off
    let f_n = max_abs(&windy, "side force (normal direction)");
    assert!(f_n < 1e-6 * f1, "force normal to the cross-flow plane {f_n} N vs {f1} N along it");
    assert!(max_abs(&windy, "side moment (throat)") > 0.0, "side moment");
    for (name, r) in [("calm", &calm), ("cross flow", &windy)] {
        let bal = metric(r, "Nozzle", "mass balance error (relative to the inflow)");
        assert!(bal.abs() < 1e-6, "{name}: mass balance error {bal}");
    }
}
