#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Sod shock tube: two pipes joined at x = 0.5 m, high-pressure air on the left.
pub fn build() -> Project {
    let mut b = B::new(
        "Sod shock tube (exact Riemann solution)",
        "Gas dynamics check: two closed pipes of air joined end to end, 1 bar / 348 K (ρ = 1 kg/m³) on the left, 0.1 bar / 279 K (ρ = 0.125 kg/m³) on the right. At t = 0 the diaphragm bursts: a shock runs right (≈ 554 m/s = 1.752·√(p_L/ρ_L)), a contact surface follows, an expansion fan runs left. Compare the pressure probes with the exact solution of the Riemann problem (plateau p* ≈ 0.303 bar).",
    );
    let l = b.add("gas_pipe", "Driver", 100.0, 100.0, &[("length", n(0.5)), ("d_a", n(0.05)), ("d_b", n(0.05)), ("ncells", i(200)), ("friction", ch("Frictionless")), ("p0", n(1e5)), ("T0", n(348.4)), ("probes", Value::Text("0.25".into()))]);
    let r = b.add("gas_pipe", "Driven", 300.0, 100.0, &[("length", n(0.5)), ("d_a", n(0.05)), ("d_b", n(0.05)), ("ncells", i(200)), ("friction", ch("Frictionless")), ("p0", n(1e4)), ("T0", n(278.7)), ("probes", Value::Text("0.1, 0.2, 0.3".into()))]);
    b.con(l, "b", r, "a");
    b.add("gas_setup", "GasSetup", 200.0, 260.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 6e-4;
    s.dt = 5e-6;
    s.out_dt = 5e-6;
    b.p
}
