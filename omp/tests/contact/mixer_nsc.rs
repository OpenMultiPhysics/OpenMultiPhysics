//! Mirrors Chrono's btest_CH_mixerNSC: spheres, boxes and cylinders dropped into a walled bin
//! are stirred by a paddle driven at constant speed, with non-smooth (NSC) contact. The motor
//! holds its speed and no object escapes the bin or falls through the floor.

use crate::common::*;

#[test]
fn mixer_nsc() {
    let mut bld = B::new("mixer", "");
    let mat = |extra: &[(&'static str, Value)]| -> Vec<(&'static str, Value)> {
        let mut v = vec![("collide", b(true)), ("friction", n(0.4)), ("restitution", n(0.0)), ("density", n(1000.0))];
        v.extend_from_slice(extra);
        v
    };
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    // floor and four walls: a 4 × 4 m bin
    let walls: [(&str, [f64; 3], [f64; 3]); 5] = [
        ("Floor", [0.0, 0.0, -0.25], [4.5, 4.5, 0.5]),
        ("WallXm", [-2.25, 0.0, 1.0], [0.5, 4.5, 2.0]),
        ("WallXp", [2.25, 0.0, 1.0], [0.5, 4.5, 2.0]),
        ("WallYm", [0.0, -2.25, 1.0], [4.5, 0.5, 2.0]),
        ("WallYp", [0.0, 2.25, 1.0], [4.5, 0.5, 2.0]),
    ];
    for (k, (name, c, s)) in walls.iter().enumerate() {
        let w = bld.add("body", name, 100.0 * k as f32, 400.0, &mat(&[("pos", v3(c[0], c[1], c[2]))]));
        bld.set_geom(w, box_asset(name, [0.0; 3], *s, [0.0; 3]));
        let fx = bld.add("fixed_joint", &format!("Fix{name}"), 100.0 * k as f32, 500.0, &[]);
        bld.con(fx, "A", w, "frame");
        bld.con(fx, "B", gnd, "frame");
    }
    // paddle 2.4 m long: its tips pass the walls at 0.8 m, more than the largest object (0.69 m, the diagonal of a
    // box), so no object can be jammed between a tip and a wall. (With a 3 m paddle, 0.5 m clearance, objects do
    // jam; a rigid speed motor and rigid contacts then contradict each other and the solver has to violate one
    // of them: the motor speed, or the object is pressed into the wall.)
    let paddle = bld.add("body", "Paddle", 600.0, 100.0, &mat(&[("pos", v3(0.0, 0.0, 0.35)), ("density", n(4000.0))]));
    bld.set_geom(paddle, box_asset("Paddle", [0.0; 3], [2.4, 0.2, 0.6], [0.0; 3]));
    let m = bld.add(
        "motor_rot",
        "Motor",
        600.0,
        200.0,
        &[
            ("mode", ch("Speed")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, 0.35)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: std::f64::consts::FRAC_PI_2 })),
        ],
    );
    bld.con(m, "rotor", paddle, "frame");
    bld.con(m, "stator", gnd, "frame");
    let mut objs = vec![];
    for k in 0..9 {
        let (x, y) = (-1.2 + 1.2 * (k % 3) as f64, -1.2 + 1.2 * (k / 3) as f64);
        let z = 1.2 + 0.3 * k as f64;
        let name = format!("Obj{k}");
        let prm = mat(&[("pos", v3(x, y, z))]);
        let obj = bld.add("body", &name, 50.0 * k as f32, 100.0, &prm);
        let asset = match k % 3 {
            0 => sphere_asset(&name, [0.0; 3], 0.25),
            1 => box_asset(&name, [0.0; 3], [0.4, 0.4, 0.4], [0.0; 3]),
            _ => cyl_asset(&name, [0.0, 0.0, -0.2], [0.0, 0.0, 0.2], 0.2),
        };
        bld.set_geom(obj, asset);
        objs.push(name);
    }
    let mut p = bld.p;
    p.study.contact_method = omp::model::ContactMethod::Nsc;
    p.study.t_end = 3.0;
    p.study.dt = 5e-3;
    p.study.out_dt = 0.02;
    // The motor speed needs a converged constraint solve. All three VI solvers hold it (measured rms: projected SOR
    // 3e-12, APGD 2e-12, Barzilai-Borwein 2e-10 rad/s). The bin walls overlap at the corners and are welded to
    // ground: bodies that cannot move do not collide with each other (before that was so, the wall-wall contacts
    // contradicted the welds, no solver could converge, and the paddle speed carried 0.06 rad/s rms of noise).
    for (solver, tol) in [
        (omp::model::LinearSolver::Psor, 1e-6),
        (omp::model::LinearSolver::Apgd, 1e-6),
        (omp::model::LinearSolver::BarzilaiBorwein, 1e-6),
    ] {
        p.study.solver = Some(solver);
        let r = run(&p, 0);
        let w = channel(&r, "Paddle", "angular velocity z");
        // over the whole stirring phase (rms error), and at the end
        let e: Vec<f64> =
            r.time.iter().zip(&w).filter(|(t, _)| **t > 0.5).map(|(_, w)| w - std::f64::consts::FRAC_PI_2).collect();
        let rms = (e.iter().map(|x| x * x).sum::<f64>() / e.len() as f64).sqrt();
        assert!(rms < tol, "{solver:?}: paddle speed rms error {rms} rad/s");
        assert!(e.last().unwrap().abs() < tol, "{solver:?}: paddle speed error {} rad/s at the end", e.last().unwrap());
        // every object stays inside the bin and on the floor: the smallest half extent is 0.2 m, so a centre is at
        // most at 1.8 m from the middle and at least 0.2 m above the floor (2 … 3 cm allowed for the penetration of
        // an impact within one 5 ms step)
        for o in &objs {
            let (x, y, z) = (channel(&r, o, "position x"), channel(&r, o, "position y"), channel(&r, o, "position z"));
            for k in 0..x.len() {
                assert!(
                    x[k].abs() < 1.82 && y[k].abs() < 1.82,
                    "{solver:?}: {o} is pressed into a wall: ({}, {})",
                    x[k],
                    y[k]
                );
                assert!(z[k] > 0.17, "{solver:?}: {o} fell into the floor: z = {}", z[k]);
            }
        }
    }
}
