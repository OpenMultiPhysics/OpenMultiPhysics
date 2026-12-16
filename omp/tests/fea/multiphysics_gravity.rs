//! Self weight of the multiphysics solids (Chrono FEA multiphysics models): a block resting on its
//! clamped base carries its full weight along the study's gravity (−z here), for the hyperelastic
//! (Neo-Hookean) and thermo-elastic parts alike: support reaction Fx = Fy = 0 and Fz = m·g = ρ·a³·g.

use crate::common::*;

#[test]
fn multiphysics_gravity() {
    let (a, rho, g) = (0.1f64, 1000.0f64, 9.81f64);
    let weight = rho * a.powi(3) * g;
    let mut fails = vec![];
    for physics in ["Hyperelastic Neo-Hookean (multiphysics)", "Thermo-elastic (multiphysics)"] {
        let mut bld = B::new("block", "");
        let blk = bld.add(
            "fe_solid",
            "Block",
            300.0,
            100.0,
            &[
                ("physics", ch(physics)),
                ("element", ch("Hexa 8 (corotational)")),
                ("size", n(0.025)),
                ("min_size", n(0.025)),
                ("E", n(1e7)),
                ("nu", n(0.3)),
                ("rho", n(rho)),
                ("gravity", b(true)),
            ],
        );
        bld.set_fe(
            blk,
            solid_box([0.0; 3], [a, a, a], vec![plane_area("base", [0.0; 3], [0.0, 0.0, 1.0]), all_area("all")]),
        );
        bld.fix(blk, "base", 100.0, 100.0);
        if physics.starts_with("Thermo") {
            // a static analysis needs every temperature imposed (here the initial one)
            let t = bld.add("temperature_bc", "T0", 500.0, 100.0, &[("T", f(FnSpec::Const { v: 293.0 }))]);
            bld.con(t, "surface", blk, "all");
        }
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        p.study.static_nonlinear = true;
        p.study.gravity = [0.0, 0.0, -g];
        let r = run(&p, 0);
        let sup = r.channels.iter().find(|c| c.name == "reaction Fz").map(|c| c.comp.clone()).expect("support");
        let (fx, fy, fz) =
            (last(&r, &sup, "reaction Fx"), last(&r, &sup, "reaction Fy"), last(&r, &sup, "reaction Fz"));
        if rel(fz, weight) >= 1e-3 || fx.abs() > 1e-3 * weight || fy.abs() > 1e-3 * weight {
            fails.push(format!("{physics}: reaction ({fx:.4}, {fy:.4}, {fz:.4}) N vs (0, 0, {weight:.4})"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
