use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Two webs with counterweights on either side of the rod, joined by the crank pin. The origin is halfway between the
/// shaft axis (x = -0.1 m) and the pin (x = 0.1 m).
fn crank_asset() -> GeometryAsset {
    let cyl = |x: f64, z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([x, 0.0, z0]), b: pv3([x, 0.0, z1]), radius: pnum(r) };
    let bar = |z: f64| GeomOp::Box { center: pv3([0.0, 0.0, z]), size: pv3([0.2, 0.05, 0.014]), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Crank",
        vec![
            ("Web front", Union, bar(0.022)),
            ("Web rear", Union, bar(-0.022)),
            ("Counterweight front", Union, cyl(-0.1, 0.015, 0.029, 0.055)),
            ("Counterweight rear", Union, cyl(-0.1, -0.029, -0.015, 0.055)),
            ("Pin boss front", Union, cyl(0.1, 0.015, 0.029, 0.034)),
            ("Pin boss rear", Union, cyl(0.1, -0.029, -0.015, 0.034)),
            ("Crank pin", Union, cyl(0.1, -0.02, 0.02, 0.0248)),
            ("Main journal front", Union, cyl(-0.1, 0.02, 0.07, 0.025)),
            ("Main journal rear", Union, cyl(-0.1, -0.07, -0.02, 0.025)),
        ],
    )
}

/// Trunk piston with three ring grooves, open at the rod side. The origin is on the pin axis.
fn piston_asset() -> GeometryAsset {
    let cyl = |x0: f64, x1: f64, r: f64| GeomOp::Cylinder { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), radius: pnum(r) };
    let mut shapes = vec![("Skirt and crown", Union, cyl(-0.04, 0.06, 0.05)), ("Inside", Subtract, cyl(-0.05, 0.03, 0.043))];
    for (name, x) in [("Oil ring groove", 0.034), ("Second ring groove", 0.043), ("Top ring groove", 0.052)] {
        shapes.push((name, Subtract, GeomOp::Torus { center: pv3([x, 0.0, 0.0]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.05), minor: pnum(0.0015) }));
    }
    shapes.push(("Wrist pin", Union, GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.045]), b: pv3([0.0, 0.0, 0.045]), radius: pnum(0.0118) }));
    cad_csg("Piston", shapes)
}

pub fn build() -> Project {
    let mut b = B::new(
        "Slider-crank",
        "A rotary motor spins the crank at 1 rev/s; the connecting rod (spherical joints at both ends) drives a piston on a prismatic guide. The crank and the piston are built from features, the rod is an imported STEP part. The crank pin is placed relative to the crank, the wrist pin relative to the piston, and the guide is 'Auto' (found from the connected parts). Check: with crank radius r = 0.2 m and rod length l = 0.5 m the piston is at x = r cos(theta) + sqrt(l^2 - r^2 sin^2(theta)), running from 0.7 m (crank at 0) to 0.3 m (at t = 0.5 s), a stroke of 2 r = 0.4 m (run: 0.3000 to 0.7000 m), with a peak speed of 1.355 m/s (run: 1.355 m/s).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 360.0, &[]);
    let crank = b.add("body", "Crank", 300.0, 80.0, &[("density", n(7800.0)), ("pos", v3(0.1, 0.0, 0.0))]);
    b.set_geom(crank, crank_asset());
    let rod = b.add("body", "Rod", 560.0, 80.0, &[("density", n(7800.0)), ("pos", v3(0.45, 0.0, 0.0))]);
    import_step(&mut b, rod, "connecting_rod");
    let piston = b.add("body", "Piston", 820.0, 80.0, &[("density", n(2700.0)), ("pos", v3(0.7, 0.0, 0.0))]);
    b.set_geom(piston, piston_asset());
    let mot = b.add("motor_rot", "CrankMotor", 300.0, 260.0, &[("mode", ch("Speed")), ("loc_mode", ch("Relative to A")), ("offset", v3(-0.1, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0)), ("fn", f(FnSpec::Const { v: 2.0 * std::f64::consts::PI }))]);
    let j1 = b.add("spherical", "CrankPin", 430.0, 200.0, &[("loc_mode", ch("Relative to A")), ("offset", v3(0.1, 0.0, 0.0))]);
    let j2 = b.add("spherical", "WristPin", 690.0, 200.0, &[("loc_mode", ch("Relative to B"))]);
    let pr = b.add("prismatic", "Cylinder", 820.0, 300.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    b.con(mot, "rotor", crank, "frame");
    b.con(mot, "stator", gnd, "frame");
    b.con(j1, "A", crank, "frame");
    b.con(j1, "B", rod, "frame");
    b.con(j2, "A", rod, "frame");
    b.con(j2, "B", piston, "frame");
    b.con(pr, "A", piston, "frame");
    b.con(pr, "B", gnd, "frame");
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    b.p
}
