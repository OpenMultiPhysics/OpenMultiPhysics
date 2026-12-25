use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

fn block(c: [f64; 3], size: [f64; 3]) -> GeomOp {
    GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) }
}

fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

/// Driving shaft: drive flange at x = -0.5 m and a fork at x = +0.5 m that holds the cross pin along y.
fn input_shaft_asset() -> GeometryAsset {
    let cheek = |y: f64| block([0.46, y, 0.0], [0.08, 0.022, 0.056]);
    let eye = |y: f64| rod([0.5, y - 0.011, 0.0], [0.5, y + 0.011, 0.0], 0.028);
    cad_union(
        "InputShaft",
        vec![
            ("Shaft", rod([-0.5, 0.0, 0.0], [0.42, 0.0, 0.0], 0.03)),
            ("Drive flange", rod([-0.5, 0.0, 0.0], [-0.47, 0.0, 0.0], 0.062)),
            ("Fork bridge", block([0.42, 0.0, 0.0], [0.04, 0.142, 0.056])),
            ("Cheek 1", cheek(0.06)),
            ("Cheek 2", cheek(-0.06)),
            ("Cheek eye 1", eye(0.06)),
            ("Cheek eye 2", eye(-0.06)),
            ("Cross pin", rod([0.5, -0.078, 0.0], [0.5, 0.078, 0.0], 0.013)),
        ],
    )
}

/// Driven shaft: a fork at x = -0.5 m, turned a quarter turn, holds the other cross pin along z.
fn output_shaft_asset() -> GeometryAsset {
    let cheek = |z: f64| block([-0.46, 0.0, z], [0.08, 0.056, 0.022]);
    let eye = |z: f64| rod([-0.5, 0.0, z - 0.011], [-0.5, 0.0, z + 0.011], 0.028);
    cad_union(
        "OutputShaft",
        vec![
            ("Shaft", rod([-0.42, 0.0, 0.0], [0.5, 0.0, 0.0], 0.03)),
            ("Fork bridge", block([-0.42, 0.0, 0.0], [0.04, 0.056, 0.142])),
            ("Cheek 1", cheek(0.06)),
            ("Cheek 2", cheek(-0.06)),
            ("Cheek eye 1", eye(0.06)),
            ("Cheek eye 2", eye(-0.06)),
            ("Cross pin", rod([-0.5, 0.0, -0.078], [-0.5, 0.0, 0.078], 0.013)),
        ],
    )
}

/// Bed plate with the drive motor and one bearing block on each shaft.
fn bedplate_asset() -> GeometryAsset {
    // direction of the driven shaft
    let (c, s) = (0.866, 0.5);
    let on_output = |d: f64| [d * c, 0.0, d * s];
    cad_csg(
        "Bedplate",
        vec![
            ("Bed plate", Union, block([-0.18, 0.0, -0.34], [2.1, 0.3, 0.03])),
            ("Motor", Union, rod([-1.2, 0.0, 0.0], [-1.03, 0.0, 0.0], 0.1)),
            ("Motor shaft", Union, rod([-1.04, 0.0, 0.0], [-0.995, 0.0, 0.0], 0.045)),
            ("Motor foot", Union, block([-1.115, 0.0, -0.21], [0.13, 0.18, 0.25])),
            ("Input bearing", Union, rod([-0.8, 0.0, 0.0], [-0.72, 0.0, 0.0], 0.062)),
            ("Input pedestal", Union, block([-0.76, 0.0, -0.19], [0.06, 0.14, 0.29])),
            ("Input bore", Subtract, rod([-0.85, 0.0, 0.0], [-0.67, 0.0, 0.0], 0.031)),
            ("Output bearing", Union, rod(on_output(0.77), on_output(0.86), 0.062)),
            ("Output pedestal", Union, block([0.81 * c, 0.0, 0.01], [0.06, 0.14, 0.69])),
            ("Output bore", Subtract, rod(on_output(0.72), on_output(0.92), 0.031)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Universal joint",
        "After demo_MBS_ujoint: a driving shaft turned by a speed motor drives an inclined shaft through a Cardan joint; with the shafts 30° apart the output speed fluctuates twice per revolution between π·cos 30° = 2.72 rad/s and π/cos 30° = 3.63 rad/s (Cardan law). The shafts end in forks whose pins form the cross; their mass and inertia are those of plain 1 m steel shafts of 30 mm radius (22.05 kg).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    // solid steel cylinder of radius 30 mm and length 1 m along x
    let m = 7800.0 * std::f64::consts::PI * 0.03 * 0.03 * 1.0;
    let (ia, it) = (0.5 * m * 0.03 * 0.03, m * (3.0 * 0.03 * 0.03 + 1.0) / 12.0);
    let s1 = b.add(
        "body",
        "InputShaft",
        280.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", v3(ia, it, it)),
            ("pos", v3(-0.5, 0.0, 0.0)),
        ],
    );
    b.set_geom(s1, input_shaft_asset());
    let s2 = b.add(
        "body",
        "OutputShaft",
        560.0,
        80.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", v3(ia, it, it)),
            ("pos", v3(0.433, 0.0, 0.25)),
            ("rot", v3(0.0, -30.0, 0.0)),
        ],
    );
    b.set_geom(s2, output_shaft_asset());
    let mot = b.add(
        "motor_rot",
        "Drive",
        280.0,
        240.0,
        &[
            ("mode", ch("Speed")),
            ("pos", v3(-1.0, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Const { v: std::f64::consts::PI })),
        ],
    );
    let uj = b.add(
        "universal",
        "Cardan",
        420.0,
        200.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0)), ("axis_b", v3(0.866, 0.0, 0.5))],
    );
    let br =
        b.add("cylindrical", "Bearing", 560.0, 260.0, &[("pos", v3(0.866, 0.0, 0.5)), ("axis", v3(0.866, 0.0, 0.5))]);
    b.con(mot, "rotor", s1, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(uj, "A", s1, "frame");
    b.con(uj, "B", s2, "frame");
    b.con(br, "A", s2, "frame");
    b.con(br, "B", gnd, "frame");
    let bed = b.add("body", "Bedplate", 80.0, 160.0, &[("fixed", yes())]);
    b.p.comp_mut(bed).unwrap().material = Some("steel_s355".into());
    b.set_geom(bed, bedplate_asset());
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
