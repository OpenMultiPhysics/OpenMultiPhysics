#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Rigid rotor in two plain hydrodynamic journal bearings: the journals settle at the eccentricity
/// and attitude angle of Ocvirk's short-bearing theory.
pub fn build() -> Project {
    let mut b = B::new(
        "Rotor in hydrodynamic journal bearings (Ocvirk short bearing)",
        "A 200 kg rigid rotor (shaft along x) spins at 3000 rpm in two plain journal bearings (D = 50 mm, L = 25 mm, radial clearance c = 50 um, oil 0.01 Pa s); each carries W = m g / 2 = 981 N. The film force comes from the Reynolds equation of the moving journal (short bearing, Gumbel pi-film), so the oil film's stiffness and damping follow from the motion. The rotor starts centred and settles on the film within 0.1 s. Checks against the short-bearing theory: Sommerfeld number S = mu N L D / W (R/c)^2 = 0.159, S (L/D)^2 = (1 - eps^2)^2 / (pi eps sqrt(pi^2 (1 - eps^2) + 16 eps^2)) gives the eccentricity ratio eps = 0.673, the attitude angle atan(pi sqrt(1 - eps^2) / (4 eps)) = 40.8 deg (the journal moves sideways, in the direction of rotation) and the minimum film h_min = c (1 - eps) = 16.4 um. Friction torque 2 pi mu omega R^3 L / (c sqrt(1 - eps^2)) + e W sin(phi) / 2 = 0.219 N m per bearing, power loss 68.9 W each. The rigid rotor is stable at this load (the whirl mode near 55 Hz decays); lighter loads (larger S) approach the oil-whirl threshold of plain bearings.",
    );
    let gnd = b.add("ground", "Housing", 80.0, 300.0, &[]);
    let w = 314.15927f64;
    let rotor = b.add(
        "body",
        "Rotor",
        420.0,
        140.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(200.0)), ("angvel", v3(w, 0.0, 0.0))],
    );
    b.set_geom(rotor, cyl_asset("Rotor", [-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], 0.025));
    let jb = |b: &mut B, name: &str, x: f64, px: f32, py: f32| -> u32 {
        b.add(
            "bearing_journal",
            name,
            px,
            py,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(x, 0.0, 0.0)),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("d", n(0.05)),
                ("l", n(0.025)),
                ("clearance", n(50e-6)),
                ("mu", n(0.01)),
                ("film", ch("Short bearing (Ocvirk, π-film)")),
                ("k_axial", n(1e8)),
            ],
        )
    };
    let ja = jb(&mut b, "JournalA", -0.15, 260.0, 300.0);
    let jbb = jb(&mut b, "JournalB", 0.15, 580.0, 300.0);
    let mot = b.add("motor_rot", "Drive", 420.0, 20.0, &[("mode", ch("Speed")), ("fn", f(FnSpec::Const { v: w })), ("axis", v3(1.0, 0.0, 0.0)), ("guide", ch("Free"))]);
    b.con(ja, "A", rotor, "frame");
    b.con(ja, "B", gnd, "frame");
    b.con(jbb, "A", rotor, "frame");
    b.con(jbb, "B", gnd, "frame");
    b.con(mot, "rotor", rotor, "frame");
    b.con(mot, "stator", gnd, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.4;
    s.dt = 2e-4;
    s.out_dt = 1e-3;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
