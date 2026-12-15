//! Winch hoist: a Torque Source on a drum shaft reels a Spatial Tendon that lifts a mass.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

const M: f64 = 5.0;
const G: f64 = 9.81;
const J: f64 = 0.05;
const R: f64 = 0.1;
const TAU0: f64 = 6.0;
const L0: f64 = 1.5;
const K: f64 = 1.0e5;
const C: f64 = 1.0e3;

/// Winch hoist on a Chrono shaft: Torque Source -> Drum shaft <- Spatial Tendon (winch) -> Load on a vertical guide.
///
/// The cable rest length shrinks by r·theta, so the load rises by r·theta and the cable pulls the drum with the torque r·T. With the
/// drum inertia J = 0.05 kg·m², drum radius r = 0.1 m, load m = 5 kg and motor torque tau0 = 6 N·m (cable stiff, taut from t = 0):
///   alpha = (tau0 - m·g·r)/(J + m·r²) = 10.95 rad/s², a = r·alpha = 1.095 m/s²,
///   T = m·(g + a) = 54.5 N, r·T = 5.45 N·m = tau0 - J·alpha,
/// and at t = 1 s the work of the motor tau0·theta = 32.9 J equals the kinetic energy (drum + load) plus the potential energy m·g·dz
/// plus the small spring energy (T² - T0²)/(2·k).
pub fn build() -> Project {
    let l_rest = L0 - M * G / K;
    let mut b = B::new(
        "Winch hoist - a motor torque on a drum shaft reels a spatial tendon",
        "A drum (J = 0.05 kg·m², radius r = 0.1 m) is driven by a Torque Source (6 N·m) and reels in a stiff Spatial Tendon (k = 100 kN/m, c = 1 kN·s/m) whose far end carries a 5 kg Load on a vertical Prismatic Joint. The tendon 'shaft' interface couples the drum to the cable: the rest length shrinks by r·θ and the cable pulls back on the drum with r·T. Two Signal Gain monitors read the 'tension' and 'length' signal outputs of the tendon. Analytic check: α = (τ0 - m·g·r)/(J + m·r²) = 10.95 rad/s², load acceleration a = r·α = 1.095 m/s², cable tension T = m·(g + a) = 54.5 N, winch torque r·T = 5.45 N·m = τ0 - J·α; after 1 s the motor work τ0·θ = 32.9 J equals the kinetic energy of drum and load plus m·g·Δz (spring energy under 0.1 J).",
    );
    let drum = b.add("shaft", "Drum", 380.0, 120.0, &[("inertia", n(J))]);
    let motor = b.add("torque_source", "Motor", 160.0, 120.0, &[("torque", fc(TAU0))]);
    let cable = b.add(
        "spatial_tendon",
        "Cable",
        560.0,
        260.0,
        &[
            ("path_json", txt(r#"[{"kind":"anchor","body":"ground","pos":[0.0,0.0,0.0]},{"kind":"anchor","body":"Load","pos":[0.0,0.0,0.0]}]"#)),
            ("stiffness", n(K)),
            ("damping", n(C)),
            ("rest_length", n(l_rest)),
            ("winch_radius", n(R)),
            ("payout", fc(0.0)),
        ],
    );
    let ground = b.add("ground", "Frame", 160.0, 420.0, &[]);
    let load = b.add("body", "Load", 560.0, 420.0, &[("mass", n(M)), ("pos", v3(0.0, 0.0, -L0))]);
    b.set_geom(load, box_asset("Load", [0.0; 3], [0.12, 0.12, 0.12], [0.0; 3]));
    let guide = b.add("prismatic", "Guide", 360.0, 420.0, &[("pos", v3(0.0, 0.0, -L0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let tmon = b.add("ctl_gain", "TensionMon", 800.0, 200.0, &[("gain", n(1.0)), ("bias", n(0.0))]);
    let lmon = b.add("ctl_gain", "LengthMon", 800.0, 320.0, &[("gain", n(1.0)), ("bias", n(0.0))]);
    b.con(motor, "out", drum, "shaft");
    b.con(cable, "shaft", drum, "shaft");
    b.con(guide, "A", load, "frame");
    b.con(guide, "B", ground, "frame");
    b.con(cable, "tension", tmon, "in");
    b.con(cable, "length", lmon, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 1.0;
    s.dt = 5e-4;
    s.out_dt = 0.005;
    b.p
}
