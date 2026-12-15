//! Cable length regulated by a PID on the active payout of a Spatial Tendon.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

// Mass m = 5 kg hangs 1.0 m below a fixed anchor on a stiff cable (k = 100 kN/m, c = 1 kN·s/m, zeta = 0.71) and a vertical
// prismatic guide. The PID reads the cable length and drives the winch payout p (reel-in, shortens the rest length).
const M: f64 = 5.0;
const G: f64 = 9.81;
const L0: f64 = 1.0;
const K: f64 = 1.0e5;
const C: f64 = 1.0e3;
const SP: f64 = 0.95;
const KI: f64 = 3.0;

/// Cable-length regulation: PID Controller -> `Cable | payout` of a Spatial Tendon holding a hanging mass.
///
/// The static cable length is L = L_rest - p + m·g/k with L_rest = L0 - m·g/k, so L = L0 - p. With a Reverse-action integral
/// controller (K_p = 0, p' = K_i·(L - r)) the payout obeys p' = K_i·(L0 - r - p), hence
///   p(t) = A·(1 - exp(-K_i·t)),  A = L0 - r = 0.05 m,  L(t) = L0 - p(t) -> r = 0.95 m,
/// and the cable tension settles at m·g = 49.05 N. The axial mode (omega_n = 141 rad/s) is much faster than the loop (K_i = 3 1/s).
pub fn build() -> Project {
    let l_rest = L0 - M * G / K;
    let mut b = B::new(
        "Tendon length control - a PID drives the winch payout of a spatial tendon",
        "A 5 kg mass hangs 1.0 m below a fixed anchor from a Spatial Tendon (k = 100 kN/m, c = 1 kN·s/m, rest length set for the static start) and slides on a vertical Prismatic Joint. A PID Controller (reverse action, K_p = 0, K_i = 3 1/s, output limited to 0 to 0.2 m) reads 'Cable | length' and writes the active reel-in payout 'Cable | payout', which shortens the rest length. Analytic check: the length follows L = L0 - p with L0 = 1.0 m, so the payout obeys p' = K_i·(L0 - r - p) and p(t) = A·(1 - exp(-K_i·t)) with A = L0 - r = 0.05 m; the length settles at the set-point r = 0.95 m (time constant 1/K_i = 0.333 s) and the tension at m·g = 49.05 N. The mass height equals minus the cable length.",
    );
    let ground = b.add("ground", "Frame", 60.0, 300.0, &[]);
    let mass = b.add("body", "Mass", 380.0, 300.0, &[("mass", n(M)), ("pos", v3(0.0, 0.0, -L0))]);
    b.set_geom(mass, box_asset("Mass", [0.0; 3], [0.12, 0.12, 0.12], [0.0; 3]));
    let guide = b.add("prismatic", "Guide", 220.0, 300.0, &[("pos", v3(0.0, 0.0, -L0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(guide, "A", mass, "frame");
    b.con(guide, "B", ground, "frame");
    let path = r#"[{"kind":"anchor","body":"ground","pos":[0.0,0.0,0.0]},{"kind":"anchor","body":"Mass","pos":[0.0,0.0,0.0]}]"#;
    b.add(
        "spatial_tendon",
        "Cable",
        380.0,
        150.0,
        &[
            ("path_json", txt(path)),
            ("stiffness", n(K)),
            ("damping", n(C)),
            ("rest_length", n(l_rest)),
            ("winch_radius", n(0.02)),
            ("payout", fc(0.0)),
        ],
    );
    b.add(
        "ctl_pid",
        "LengthPID",
        60.0,
        150.0,
        &[
            ("meas", txt("Cable | length")),
            ("sp", fc(SP)),
            ("target", txt("Cable | payout")),
            ("action", ch(omp_core::control::ACTIONS[1])),
            ("kp", n(0.0)),
            ("ki", n(KI)),
            ("u_min", n(0.0)),
            ("u_max", n(0.2)),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 3.0;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    b.p
}
