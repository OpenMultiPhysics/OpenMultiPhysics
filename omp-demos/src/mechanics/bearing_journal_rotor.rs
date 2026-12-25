use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Rotor drum on a shaft with two 50 mm journals; the shaft axis is x and the origin is its middle. The body has
/// the inertia of this shape in steel, scaled to 200 kg.
fn rotor_asset() -> GeometryAsset {
    let cyl =
        |x0: f64, x1: f64, r: f64| GeomOp::Cylinder { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), radius: pnum(r) };
    cad_union(
        "Rotor",
        vec![
            ("Shaft", cyl(-0.12, 0.12, 0.03)),
            ("Journal A", cyl(-0.185, -0.12, 0.025)),
            ("Journal B", cyl(0.12, 0.185, 0.025)),
            ("Shaft end left", cyl(-0.2, -0.185, 0.018)),
            ("Shaft end right", cyl(0.185, 0.2, 0.018)),
            ("Drum", cyl(-0.11, 0.11, 0.192)),
            ("Coupling half", cyl(0.187, 0.2, 0.032)),
        ],
    )
}

/// Two plain bearing blocks with oil cups on a base plate, the shaft axis 0.25 m above the origin. The bores have the
/// 50 um radial clearance of the oil film.
fn pedestals_asset() -> GeometryAsset {
    let bx =
        |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let along_x = |x: f64, half: f64, r: f64| GeomOp::Cylinder {
        a: pv3([x - half, 0.0, 0.25]),
        b: pv3([x + half, 0.0, 0.25]),
        radius: pnum(r),
    };
    let cup = |x: f64| GeomOp::Cylinder { a: pv3([x, 0.0, 0.29]), b: pv3([x, 0.0, 0.33]), radius: pnum(0.012) };
    cad_csg(
        "Pedestals",
        vec![
            ("Base plate", Union, bx([0.0, 0.0, 0.015], [0.4, 0.3, 0.03])),
            ("Web A", Union, bx([-0.15, 0.0, 0.135], [0.03, 0.13, 0.23])),
            ("Web B", Union, bx([0.15, 0.0, 0.135], [0.03, 0.13, 0.23])),
            ("Bearing boss A", Union, along_x(-0.15, 0.016, 0.055)),
            ("Bearing boss B", Union, along_x(0.15, 0.016, 0.055)),
            ("Oil cup A", Union, cup(-0.15)),
            ("Oil cup B", Union, cup(0.15)),
            ("Bore A", Subtract, along_x(-0.15, 0.025, 0.02505)),
            ("Bore B", Subtract, along_x(0.15, 0.025, 0.02505)),
        ],
    )
}

/// Rigid rotor in two plain hydrodynamic journal bearings: the journals settle at the eccentricity
/// and attitude angle of Ocvirk's short-bearing theory.
pub fn build() -> Project {
    let mut b = B::new(
        "Rotor in hydrodynamic journal bearings (Ocvirk short bearing)",
        "A 200 kg rigid rotor (shaft along x) spins at 3000 rpm in two plain journal bearings (D = 50 mm, L = 25 mm, radial clearance c = 50 um, oil 0.01 Pa s); each carries W = m g / 2 = 981 N. The film force comes from the Reynolds equation of the moving journal (short bearing, Gumbel pi-film), so the oil film's stiffness and damping follow from the motion. The rotor starts centred and settles on the film within 0.1 s. Checks against the short-bearing theory: Sommerfeld number S = mu N L D / W (R/c)^2 = 0.159, S (L/D)^2 = (1 - eps^2)^2 / (pi eps sqrt(pi^2 (1 - eps^2) + 16 eps^2)) gives the eccentricity ratio eps = 0.673, the attitude angle atan(pi sqrt(1 - eps^2) / (4 eps)) = 40.8 deg (the journal moves sideways, in the direction of rotation) and the minimum film h_min = c (1 - eps) = 16.4 um. Friction torque 2 pi mu omega R^3 L / (c sqrt(1 - eps^2)) + e W sin(phi) / 2 = 0.219 N m per bearing, power loss 68.9 W each. The rigid rotor is stable at this load (the whirl mode near 55 Hz decays); lighter loads (larger S) approach the oil-whirl threshold of plain bearings. The rotor drum and the bearing blocks are drawn for orientation; mass and inertia are given on the body.",
    );
    // the two bearing blocks on their base plate; a fixed body so that they can be drawn
    let gnd = b.add("body", "Housing", 80.0, 300.0, &[("pos", v3(0.0, 0.0, -0.25)), ("fixed", yes())]);
    b.set_geom(gnd, pedestals_asset());
    let w = 314.15927f64;
    let rotor = b.add(
        "body",
        "Rotor",
        420.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(200.0)),
            ("inertia", v3(3.635, 2.682, 2.682)),
            ("angvel", v3(w, 0.0, 0.0)),
        ],
    );
    b.set_geom(rotor, rotor_asset());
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
    let mot = b.add(
        "motor_rot",
        "Drive",
        420.0,
        20.0,
        &[
            ("mode", ch("Speed")),
            ("fn", f(FnSpec::Const { v: w })),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("guide", ch("Free")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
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
