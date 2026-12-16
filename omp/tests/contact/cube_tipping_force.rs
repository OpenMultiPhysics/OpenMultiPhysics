//! Tipping of a small cube: the contact points of a box lie on its true faces, whatever the collision margin.
//!
//! A cube of side b = 5 cm (ρ = 1000 kg/m³, m = 0.125 kg) stands on the floor (μ = 0.8). A horizontal force F acts at
//! the middle of its top face (height h = b). Moments about the leading bottom edge: the cube tips when
//! F·h > m·g·b/2, i.e. F_tip = m·g/2 = 0.613 N (below the sliding limit μ·m·g = 0.981 N, so it does not slide first).
//! A contact patch narrowed by a collision margin c on each side would tip at F·h = m·g·(b/2 − c): 40 % less for the
//! 0.01 m margin that used to be the default for every body.
//!
//! The test brackets F_tip within ±5 % for both contact methods: at 0.95·F_tip the cube stays (center height within
//! 0.2 mm, |ω| < 0.05 rad/s after 0.3 s), at 1.05·F_tip it tips (net moment 0.05·m·g·b/2 about the edge, inertia
//! 2/3·m·b²: angular acceleration 7.4 rad/s², growing as the weight's lever arm shrinks; the center rises by more than
//! 1 mm within 0.3 s). Source: statics of a rigid block (e.g. Meriam & Kraige, Statics, ch. 6, tipping vs. slipping).

use crate::common::*;
use omp::model::{ContactMethod, LinearSolver};

fn cube(method: ContactMethod, force: f64) -> (f64, f64) {
    let side = 0.05;
    let mut bld = B::new("tipping cube", "");
    bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.8)), ("restitution", n(0.0))]);
    let c = bld.add(
        "body",
        "Cube",
        200.0,
        0.0,
        &[
            ("density", n(1000.0)),
            ("pos", v3(0.0, 0.0, side / 2.0)),
            ("collide", b(true)),
            ("friction", n(0.8)),
            ("restitution", n(0.0)),
        ],
    );
    bld.set_geom(c, box_asset("Cube", [0.0; 3], [side, side, side], [0.0; 3]));
    let push = bld.add(
        "force",
        "Push",
        400.0,
        0.0,
        &[("dir", v3(force, 0.0, 0.0)), ("point", v3(0.0, 0.0, side)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(push, "to", c, "frame");
    let mut p = bld.p;
    p.study.contact_method = method;
    if method == ContactMethod::Nsc {
        p.study.solver = Some(LinearSolver::BarzilaiBorwein);
    }
    p.study.t_end = 0.3;
    p.study.dt = if method == ContactMethod::Smc { 1e-4 } else { 1e-3 };
    p.study.out_dt = 1e-2;
    let r = run(&p, 0);
    (last(&r, "Cube", "position z") - side / 2.0, last(&r, "Cube", "angular velocity y"))
}

#[test]
fn cube_tipping_force() {
    let f_tip = 0.125 * 9.81 / 2.0;
    let mut fails = vec![];
    for method in [ContactMethod::Nsc, ContactMethod::Smc] {
        let (dz, w) = cube(method, 0.95 * f_tip);
        println!("{method:?} 0.95·F_tip: center rise {dz:.3e} m, angular velocity {w:.3e} rad/s");
        if dz.abs() > 2e-4 || w.abs() > 0.05 {
            fails.push(format!("{method:?}: the cube tips at 0.95·F_tip (center rise {dz:.3e} m, ω = {w:.3e} rad/s)"));
        }
        let (dz, w) = cube(method, 1.05 * f_tip);
        println!("{method:?} 1.05·F_tip: center rise {dz:.3e} m, angular velocity {w:.3e} rad/s");
        if dz < 1e-3 || w < 0.5 {
            fails.push(format!(
                "{method:?}: the cube does not tip at 1.05·F_tip (center rise {dz:.3e} m, ω = {w:.3e} rad/s)"
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
