//! An undamped mass on a linear spring-damper (c = 0) under gravity: the energy monitor's total
//! (kinetic + gravitational + elastic ½·k·(l − l0)²) stays constant, and its elastic part matches
//! the spring's deflection.

use crate::common::*;

#[test]
fn spring_energy_conservation() {
    let (m, k) = (1.0, 100.0);
    let mut bld = B::new("spring energy", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let mass = bld.add(
        "body",
        "Mass",
        100.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m)), ("pos", v3(0.0, 0.0, -1.0))],
    );
    bld.set_geom(mass, sphere_asset("Mass", [0.0; 3], 0.05));
    let guide = bld.add("prismatic", "Guide", 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let sp = bld.add(
        "tsda",
        "Spring",
        0.0,
        100.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, -1.0)), ("k", n(k)), ("c", n(0.0)), ("l0", n(1.0))],
    );
    bld.add("energy_probe", "Energy", 200.0, 100.0, &[]);
    bld.con(guide, "A", mass, "frame");
    bld.con(guide, "B", gnd, "frame");
    bld.con(sp, "A", gnd, "frame");
    bld.con(sp, "B", mass, "frame");
    let mut p = bld.p;
    p.study.t_end = 2.0;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-3;
    p.study.integrator = Integrator::Hht;
    let r = run(&p, 0);
    let total = channel(&r, "Energy", "total mechanical energy");
    let elastic = channel(&r, "Energy", "elastic energy (springs)");
    let defl = channel(&r, "Spring", "deflection");
    // energy exchanged: the spring stores up to ½·k·(2·m·g/k)² at the lowest point
    let scale = 0.5 * k * (2.0 * m * 9.81 / k).powi(2);
    let drift = total.iter().fold(0.0f64, |a, e| a.max((e - total[0]).abs()));
    assert!(drift < 5e-3 * scale, "total energy drifts by {drift} J (scale {scale} J)");
    let emax = elastic.iter().cloned().fold(0.0, f64::max);
    assert_rel_below(emax, scale, 1e-2, "max elastic energy");
    for i in 0..r.time.len() {
        assert_abs_below(
            elastic[i],
            0.5 * k * defl[i] * defl[i],
            1e-9 * scale.max(1.0),
            &format!("elastic energy at {}", r.time[i]),
        );
    }
}
