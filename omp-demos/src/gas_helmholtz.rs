#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Helmholtz resonator: 2 L cavity behind a 0.2 m × 20 mm neck, 2 kPa over ambient at t = 0.
pub fn build() -> Project {
    let mut b = B::new(
        "Helmholtz resonator ringing",
        "A 2 L cavity (gas_volume, 101.325 kPa + 2 kPa, 25 °C) discharges through a 0.2 m long, 20 mm diameter neck (gas_pipe, 25 cells, wall friction) into the ambient. The cavity air is the spring and the neck gas plug the mass: the pressure rings down at the Helmholtz frequency f = c/(2π)·√(A/(V·L_eff)) with the effective neck length L_eff = L + 0.85·r (flanged inner end, cavity side) + 0.61·r (unflanged outer end) = 0.2146 m: f ≈ 47 Hz (the 1D neck has no end correction: L_eff = L = 0.2 m gives ≈ 49 Hz). Wall friction in the neck damps the ringing; the pressure probe sits in the middle of the neck.",
    );
    let (v, l, d) = (2e-3, 0.2, 0.02);
    let cav = b.add("gas_volume", "Cavity", 300.0, 100.0, &[("v", n(v)), ("p0", n(101325.0 + 2000.0)), ("T0", n(298.15))]);
    let neck = b.add("gas_pipe", "Neck", 500.0, 100.0, &[("length", n(l)), ("d_a", n(d)), ("d_b", n(d)), ("ncells", i(25)), ("p0", n(101325.0)), ("T0", n(298.15)), ("probes", Value::Text("0.1".into()))]);
    let amb = b.add("gas_ambient", "Atmosphere", 700.0, 100.0, &[]);
    b.con(cav, "a", neck, "a");
    b.con(neck, "b", amb, "node");
    b.add("gas_setup", "GasSetup", 400.0, 260.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.4;
    s.dt = 1e-4;
    s.out_dt = 2e-4;
    b.p
}
