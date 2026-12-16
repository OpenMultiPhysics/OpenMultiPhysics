//! Field force of a motion link on a spring-mounted armature. A U-core electromagnet (200 turns, linear iron
//! mu_r = 5000, two 2 mm gaps of 20 mm x 50 mm) attracts an armature body on a y-prismatic joint held by a spring
//! k = 5e4 N/m. The virtual-work force on the body is balanced by the spring in the static solution:
//!   k x = F_y,   and F_y ~ -(B_gl^2 + B_gr^2) A_g / (2 mu0) from the two gap probes.
//! The 2D mesh does not follow the body, so F_y is constant during the settling. Checked: spring balance, the
//! gap-field estimate, the force law F ~ I^2 (linear iron: half the current gives a quarter of the force and of
//! the displacement), and reversed current (the attraction does not change sign).
//!
//! Tolerances: the static equilibrium of a linear spring under a constant load is exact up to the solver tolerance,
//! 1e-4 of the displacement (a 0.58 mm displacement); the probe-based force omits the fringing flux and is
//! compared to 18%, the same bound as the Maxwell-stress check of this geometry; F ~ I^2 holds to 1e-6 for linear
//! iron (the matrix does not depend on the current).

use crate::common::*;
use omp::mag::MU0;

const K: f64 = 5e4;
const Y0: f64 = 0.012;
const A_G: f64 = 0.020 * 0.050;

struct Out {
    fy: f64,
    x: f64,
    bl: f64,
    br: f64,
}

fn solve(p: &Project) -> Out {
    let r = run(p, 0);
    Out {
        fy: last(&r, "ForceLink", "force y"),
        x: last(&r, "Armature", "position y") - Y0,
        bl: last(&r, "GapLeft", "By"),
        br: last(&r, "GapRight", "By"),
    }
}

fn with_current(p: &Project, i: f64) -> Project {
    let mut q = p.clone();
    let coil = q.components.iter().find(|c| c.name == "Coil").unwrap().id;
    q.set(coil, "i_src", f(FnSpec::Const { v: i }));
    q
}

#[test]
fn spring_balances_field_force_on_armature() {
    let p = demo_id("mag_armature_spring_equilibrium");
    let o = solve(&p);

    assert!(o.fy < -5.0, "armature must be attracted toward the core: F_y = {} N", o.fy);
    assert!((K * o.x - o.fy).abs() < 1e-4 * o.fy.abs(), "spring k x = {} N vs field force {} N", K * o.x, o.fy);
    let f_gap = -(o.bl * o.bl + o.br * o.br) * A_G / (2.0 * MU0);
    assert!(
        rel(o.fy, f_gap) < 0.18,
        "F_y = {} N vs gap-field estimate {f_gap} N (B_l = {}, B_r = {})",
        o.fy,
        o.bl,
        o.br
    );

    let half = solve(&with_current(&p, 1.5));
    assert_rel_close(half.fy, 0.25 * o.fy, 1e-6, "force at half current");
    assert_rel_close(half.x, 0.25 * o.x, 1e-4, "displacement at half current");

    let rev = solve(&with_current(&p, -3.0));
    assert_rel_close(rev.fy, o.fy, 1e-6, "force with reversed current");
    assert!(rev.x < 0.0, "the attraction does not reverse with the current: x = {}", rev.x);
}
