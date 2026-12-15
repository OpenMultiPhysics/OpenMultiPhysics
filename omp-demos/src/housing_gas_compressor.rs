#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A turbo compressor that takes its power from a spinning flywheel, its casing on a free body.
/// The torque on the shaft and the torque on the casing are equal and opposite: J_f·dω_f/dt = −J_b·dω_b/dt at every
/// instant, so J_f·(ω_f − ω_f0) + J_b·ω_b = 0.
pub fn build() -> Project {
    let mut b = B::new(
        "Turbo compressor on a free casing - reaction torque against shaft torque",
        "A Moore–Greitzer turbo compressor (tip radius 50 mm, flow area 40 cm², default characteristic) pumping from ambient intake (1.01325 bar) to a pressurized discharge boundary (1.20 bar) is driven by a 0.001 kg·m² flywheel that starts at 5000 rad/s (47 750 rpm) with nothing else on the shaft. The casing (the housing interface) is wired to a free 2 kg body of 0.1 kg·m² about the shaft axis, without gravity or joints. The compressor loads the flywheel against the pressure rise, slowing it while the shaft torque reacts equally and oppositely on the casing. \
Check: at every output sample the two accelerations satisfy J_f·α_f + J_b·α_b = 0 (the reaction torque is the negative of the shaft torque) and J_f·(ω_f − ω_f0) + J_b·ω_b = 0, so the casing turns forward at ω_b = J_f·(ω_f0 − ω_f)/J_b.",
    );
    b.add("gas_setup", "GasSetup", 0.0, 0.0, &[]);
    let inl = b.add("gas_ambient", "Intake", 60.0, 120.0, &[]);
    let c = b.add("gas_compressor", "Compressor", 300.0, 120.0, &[("housing_axis", v3(0.0, 0.0, 1.0))]);
    let out = b.add("gas_ambient", "Discharge", 540.0, 120.0, &[("p", n(1.2e5))]);
    let w = b.add("shaft", "Flywheel", 300.0, 280.0, &[("inertia", n(1e-3)), ("speed0", n(5000.0))]);
    let fr = b.add("body", "Frame", 300.0, 0.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(2.0)), ("inertia", v3(0.1, 0.1, 0.1))]);
    b.set_geom(fr, box_asset("Frame", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    b.con(inl, "node", c, "in");
    b.con(c, "out", out, "node");
    b.con(c, "shaft", w, "shaft");
    b.con(c, "housing", fr, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
