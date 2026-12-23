//! Effective modal masses: the first bending mode of a clamped-free uniform beam carries 61.3 % of
//! the beam mass in its bending direction (Euler–Bernoulli), and the single mode of a mass on a spring
//! carries all of the mass.

use crate::common::*;

#[test]
fn modal_effective_mass() {
    // cantilever with a rectangular section: the y and z bending modes are distinct
    let (l, wy, wz, rho) = (1.0f64, 0.01f64, 0.02f64, 7800.0f64);
    let mass = rho * wy * wz * l;
    let mut bld = B::new("cantilever", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("wy", n(wy)),
            ("wz", n(wz)),
            ("E", n(2e11)),
            ("nu", n(0.3)),
            ("rho", n(rho)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p.study.n_modes = 4;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    assert!(r.modes.len() >= 2);
    // the first two modes are the first bending modes about the two section axes
    for j in [1usize, 2] {
        let m: f64 = r.modes[..2].iter().map(|m| m.eff_mass[j]).sum();
        assert_rel_below(
            m / mass,
            0.613,
            0.02,
            &format!("axis {j}: first bending mode effective mass of the beam mass"),
        );
    }

    // mass on a vertical spring: one mode with all of the mass along z
    let (m, k) = (5.0, 100.0);
    let mut bld = B::new("hanging mass", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let blk = bld.add(
        "body",
        "Block",
        200.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m)), ("pos", v3(0.0, 0.0, 1.0))],
    );
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let rail = bld.add("prismatic", "Rail", 100.0, 0.0, &[("pos", v3(0.0, 0.0, 1.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let spring = bld.add(
        "tsda",
        "Spring",
        100.0,
        100.0,
        &[("pa", v3(0.0, 0.0, 1.0)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(k)), ("c", n(0.0)), ("l0", n(1.0))],
    );
    for c in [rail, spring] {
        bld.con(c, "A", blk, "frame");
        bld.con(c, "B", gnd, "frame");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p.study.n_modes = 1;
    let r = run(&p, 0);
    let me = r.modes[0].eff_mass;
    assert_rel_below(me[2], m, 0.02, "spring-mass effective mass z");
    assert!(me[0].abs() < 1e-6 * m && me[1].abs() < 1e-6 * m, "spring-mass effective mass x/y {me:?}");
}
