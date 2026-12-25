//! Cable length regulated by a PID on the active payout of a Spatial Tendon.
use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Slotted calibration weight under a lifting eye. The origin is the centre of the eye, where the cable ends and where
/// the mass of the body is placed.
fn weight_asset() -> GeometryAsset {
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    let slot =
        GeomOp::Box { center: pv3([0.035, 0.0, -0.075]), size: pv3([0.07, 0.012, 0.11]), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Weight",
        vec![
            ("Disc stack", Union, cyl(-0.12, -0.032, 0.048)),
            (
                "Disc joint",
                Subtract,
                GeomOp::Torus {
                    center: pv3([0.0, 0.0, -0.076]),
                    axis: pv3([0.0, 0.0, 1.0]),
                    major: pnum(0.048),
                    minor: pnum(0.002),
                },
            ),
            ("Slot", Subtract, slot),
            ("Hanger rod", Union, cyl(-0.125, -0.012, 0.007)),
            (
                "Lifting eye",
                Union,
                GeomOp::Torus {
                    center: pv3([0.0; 3]),
                    axis: pv3([0.0, 1.0, 0.0]),
                    major: pnum(0.012),
                    minor: pnum(0.0035),
                },
            ),
        ],
    )
}

/// Post with a jib that carries the winch drum at the fixed end of the cable (the origin of the frame).
fn gantry_asset() -> GeometryAsset {
    let bar = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let drum = |y0: f64, y1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([-0.02, y0, 0.0]),
        b: pv3([-0.02, y1, 0.0]),
        radius: pnum(r),
    };
    cad_csg(
        "Gantry",
        vec![
            ("Base plate", Union, bar([-0.28, 0.0, -1.39], [0.36, 0.30, 0.02])),
            ("Post", Union, bar([-0.28, 0.0, -0.65], [0.06, 0.06, 1.48])),
            ("Jib", Union, bar([-0.16, 0.0375, 0.0], [0.30, 0.025, 0.05])),
            ("Drum shaft", Union, drum(-0.02, 0.045, 0.006)),
            ("Winch drum", Union, drum(-0.018, 0.018, 0.02)),
            ("Drum flange front", Union, drum(-0.022, -0.016, 0.034)),
            ("Drum flange rear", Union, drum(0.016, 0.022, 0.034)),
            ("Winch motor", Union, drum(0.045, 0.11, 0.032)),
        ],
    )
}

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
    // the drawn weight does not set the mass properties: they are those of a 0.12 m cube about the cable end
    let mass = b.add(
        "body",
        "Mass",
        380.0,
        300.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(0.012, 0.012, 0.012)),
            ("pos", v3(0.0, 0.0, -L0)),
        ],
    );
    b.set_geom(mass, weight_asset());
    let gantry = b.add("body", "Gantry", 60.0, 420.0, &[("fixed", yes()), ("collide", no())]);
    b.set_geom(gantry, gantry_asset());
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
